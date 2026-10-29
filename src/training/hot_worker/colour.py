"""Colour changes that make one environment look like another: a Fourier style swap and colour-grading looks.

**Fourier style swap** (Fourier domain adaptation, Yang and Soatto 2020). The amplitude of the low frequencies of an image is
its overall colour and light: the tint of the ground, the haze, the brightness. The phase, and the high frequencies, are where the
edges and shapes are. Taking the low-frequency amplitude from another image and keeping the phase gives the image the colour and
light of the other one, with its own buildings in the same places, so the labels still fit. The other images are those of the
batch, which are from different projects.

**Looks** are colour gradings of the kind photographers and film makers use: a warmer or cooler white balance, hazier, more
vivid, drier. A look is a 3D lookup table (LUT): a cube that says which colour every colour becomes. The built-in looks are made
from a few parameters (`Look`), and the `.cube` files that colourists share can be used as they are (`load_cubes`).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

LUT_SIZE = 17  # points per side of the colour cube
MAX_RATIO = 1.45  # no frequency of the style swap changes in amplitude by more than this factor, up or down (40% at the widest amount)


@dataclass(frozen=True)
class Look:
    """A colour grading by its parts; the defaults leave a colour as it is."""

    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)  # white balance: red, green and blue multiplied
    gamma: float = 1.0  # above 1 darkens the midtones
    contrast: float = 1.0  # around mid grey
    saturation: float = 1.0
    fade: float = 0.0  # how far the blacks are lifted towards `tint`: haze, faded film
    tint: tuple[float, float, float] = (0.5, 0.55, 0.6)


# What aerial imagery of different places and times looks like: the light, the air and the ground
LOOKS = {
    "warm": Look(gains=(1.08, 1.0, 0.9), saturation=1.05),
    "cool": Look(gains=(0.92, 1.0, 1.08)),
    "hazy": Look(contrast=0.85, saturation=0.8, fade=0.1),
    "vivid": Look(contrast=1.12, saturation=1.35),
    "arid": Look(gains=(1.06, 1.02, 0.88), saturation=0.85, fade=0.03, tint=(0.6, 0.55, 0.45)),
    "lush": Look(gains=(0.95, 1.07, 0.95), saturation=1.15),
    "low sun": Look(gains=(1.1, 0.97, 0.88), gamma=1.15, contrast=1.05),
    "overcast": Look(gains=(0.97, 1.0, 1.03), contrast=0.82, saturation=0.75),
}


def grade(rgb: Tensor, look: Look) -> Tensor:
    """`rgb` (..., 3) in [0, 1] graded by `look`."""
    x = (rgb * torch.tensor(look.gains, device=rgb.device)).clamp(0, 1) ** look.gamma
    x = (x - 0.5) * look.contrast + 0.5
    luma = (x * torch.tensor([0.299, 0.587, 0.114], device=rgb.device)).sum(-1, keepdim=True)
    x = luma + (x - luma) * look.saturation
    return (x * (1 - look.fade) + look.fade * torch.tensor(look.tint, device=rgb.device)).clamp(0, 1)


def identity_grid(size: int = LUT_SIZE) -> Tensor:
    """(size, size, size, 3): the colour at each point of a cube, indexed [blue][green][red], red varying fastest."""
    axis = torch.linspace(0, 1, size)
    blue, green, red = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([red, green, blue], -1)


def lut_of(look: Look) -> Tensor:
    """The cube (3, size, size, size) of a look."""
    return grade(identity_grid(), look).permute(3, 0, 1, 2)


def read_cube(path: Path) -> Tensor:
    """A `.cube` file (the 3D LUT format of Adobe and Resolve) as a cube (3, LUT_SIZE, LUT_SIZE, LUT_SIZE) of colours in [0, 1]."""
    size = 0
    rows: list[list[float]] = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif line and (line[0].isdigit() or line[0] in "-."):
            rows.append([float(v) for v in line.split()])
    if size < 2 or len(rows) != size**3:
        raise ValueError(f"{path} is not a 3D .cube file: LUT_3D_SIZE {size} with {len(rows)} colours")
    cube = torch.tensor(rows).reshape(size, size, size, 3).permute(3, 0, 1, 2).clamp(0, 1)
    if size == LUT_SIZE:
        return cube
    return F.interpolate(cube[None], size=(LUT_SIZE,) * 3, mode="trilinear", align_corners=True)[0]


def load_cubes(folder: Path) -> dict[str, Tensor]:
    """The cubes of the `.cube` files in a folder, by file name."""
    return {path.stem: read_cube(path) for path in sorted(folder.glob("*.cube"))}


def apply_luts(x: Tensor, luts: Tensor, strength: Tensor) -> Tensor:
    """Grade the images `x` (B, 3, H, W) in [0, 1] with a cube each, `luts` (B, 3, N, N, N), by `strength` (B,): 0 leaves an image
    as it is, 1 gives the graded one."""
    grid = x.permute(0, 2, 3, 1).clamp(0, 1) * 2 - 1  # a colour is a point in the cube: (red, green, blue) are its x, y, z
    graded = F.grid_sample(luts, grid[:, None], mode="bilinear", padding_mode="border", align_corners=True)[:, :, 0]
    return x + strength.view(-1, 1, 1, 1) * (graded - x)


def fill_black(x: Tensor, black: Tensor) -> Tensor:
    """`x` (B, 3, H, W) with its black pixels (`black`, (B, 1, H, W) bool) given the average colour of the others, per image: where
    there is no imagery there is no colour, and black pulls the average brightness of the spectrum down."""
    keep = (~black).float()
    mean = (x * keep).sum((2, 3), keepdim=True) / keep.sum((2, 3), keepdim=True).clamp(min=1)
    return torch.where(black, mean, x)


# torch.fft is untyped: these give its functions their signatures
def _fft2(x: Tensor) -> Tensor:
    return torch.fft.fft2(x)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # torch.fft is untyped


def _ifft2(x: Tensor) -> Tensor:
    return torch.fft.ifft2(x)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # torch.fft is untyped


def _fftshift(x: Tensor) -> Tensor:
    return torch.fft.fftshift(x, dim=(-2, -1))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # torch.fft is untyped


def _ifftshift(x: Tensor) -> Tensor:
    return torch.fft.ifftshift(x, dim=(-2, -1))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # torch.fft is untyped


def fourier_style(x: Tensor, reference: Tensor, beta: float, amount: Tensor) -> Tensor:
    """The colour and light of `reference` in `x`, both (B, 3, H, W) in [0, 1].

    The low frequencies of the amplitude spectrum of `x`, a square of the lowest `beta` of them (a share of the side), are
    moved towards those of `reference` by `amount` (B,), 0 to 1; its phase and its other frequencies stay. No frequency is made
    more than MAX_RATIO times larger or smaller than it was, so a reference that is very different (much brighter, another
    colour altogether) still changes the image only by a moderate amount.
    """
    spectrum, other = _fft2(x), _fft2(reference)
    amplitude, phase = _fftshift(spectrum.abs()), spectrum.angle()
    wanted = _fftshift(other.abs())
    height, width = x.shape[-2:]
    reach = max(1, math.floor(beta * min(height, width)))
    rows, cols = slice(height // 2 - reach, height // 2 + reach + 1), slice(width // 2 - reach, width // 2 + reach + 1)
    amount = amount.view(-1, 1, 1, 1)
    own = amplitude[..., rows, cols]
    wanted = own * (wanted[..., rows, cols] / own.clamp(min=1e-6)).clamp(1 / MAX_RATIO, MAX_RATIO)
    amplitude[..., rows, cols] = (1 - amount) * own + amount * wanted
    return _ifft2(_ifftshift(amplitude) * torch.exp(1j * phase)).real.clamp(0, 1)
