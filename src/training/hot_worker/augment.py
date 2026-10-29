"""GPU augmentation of a batch of images in [0, 1]: other environments' colours, colour gradings, jitter and noise.

The geometry (shifts, zoom, turns by any angle, mirroring) is made before, from the map around the tile (`windows`), so that the
targets are made in the same frame as the image. The sampling of the colour ops follows kornia's ColorJitter, in plain torch.
"""

import random
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .colour import LOOKS, apply_luts, fill_black, fourier_style, lut_of


def gray(x: Tensor) -> Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def brightness(x: Tensor, factor: Tensor) -> Tensor:
    return (x * factor.view(-1, 1, 1, 1)).clamp(0, 1)


def contrast(x: Tensor, factor: Tensor) -> Tensor:
    factor = factor.view(-1, 1, 1, 1)
    return (x * factor + gray(x).mean((1, 2, 3), True) * (1 - factor)).clamp(0, 1)


def saturation(x: Tensor, factor: Tensor) -> Tensor:
    factor = factor.view(-1, 1, 1, 1)
    return ((1 - factor) * gray(x) + factor * x).clamp(0, 1)


def hue(x: Tensor, turns: Tensor) -> Tensor:
    """Rotate the hue by `turns` (a share of the colour circle), through HSV like kornia's adjust_hue."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    value = x.amax(1)
    chroma = value - x.amin(1)
    safe = chroma.clamp(min=1e-8)
    sector = torch.where(
        value == r,
        ((g - b) / safe) % 6,
        torch.where(value == g, (b - r) / safe + 2, (r - g) / safe + 4),
    )
    h = torch.where(chroma == 0, torch.zeros_like(value), sector) / 6
    s = chroma / (value + 1e-8)
    h = (h + turns.view(-1, 1, 1)) % 1.0

    def channel(n: int) -> Tensor:
        k = (n + h * 6) % 6
        return value - value * s * torch.clamp(torch.minimum(torch.minimum(k, 4 - k), torch.ones_like(h)), min=0)

    return torch.stack([channel(5), channel(3), channel(1)], 1)


BLACK = 2 / 255  # a pixel whose every channel is at most this is black, as in the nodata step: no imagery, or a window that sees nothing


@dataclass
class Applied:
    """What `Augment.apply` did to one image of a batch, for a viewer to say."""

    style_from: int | None  # the index in the batch of the image whose colour and light it was given
    style_amount: float
    look: str | None
    look_strength: float


class Augment:
    """Colour on the images of a batch: the colour and light of other images, a colour grading, jitter, and noise, in that order.
    Pixels that are black (no imagery) are left black."""

    STYLE_SHARE = 0.3  # of the samples are given the colour and light of another image of the batch
    STYLE_AMOUNT = (0.3, 0.9)  # how far, drawn evenly
    # how many of the lowest frequencies (a share of the side) are swapped, drawn evenly for a batch: the colour and light, not the layout
    STYLE_BETA = (0.002, 0.005)
    LOOK_SHARE = 0.5  # of the samples are graded with a look
    LOOK_STRENGTH = (0.3, 1.0)

    def __init__(self, device: torch.device, compiled: bool = True, cubes: dict[str, Tensor] | None = None) -> None:
        """`cubes` are looks besides the built-in ones, such as those of `colour.load_cubes`."""
        self.device = device
        # (op, the factor that leaves the image as it is), in the order brightness, contrast, saturation, hue
        ops: list[tuple[Callable[[Tensor, Tensor], Tensor], float]] = [(brightness, 1.0), (contrast, 1.0), (saturation, 1.0), (hue, 0.0)]
        self._ops = [(torch.compile(op) if compiled else op, identity) for op, identity in ops]
        looks = {**{name: lut_of(look) for name, look in LOOKS.items()}, **(cubes or {})}
        self.look_names = list(looks)
        self._cubes = torch.stack(list(looks.values())).to(device)

    def jitter(self, x: Tensor, p: float, widths: tuple[float, float, float, float]) -> Tensor:
        """ColorJitter(brightness, contrast, saturation, hue) on a random share p of the samples, the ops in a random order.
        A width of 0 leaves that op out."""
        batch = len(x)
        applied = torch.rand(batch, device=self.device) < p
        for i in [int(k) for k in torch.randperm(len(self._ops))]:
            width = widths[i]
            if not width:
                continue
            op, identity = self._ops[i]
            factor = torch.empty(batch, device=self.device).uniform_(-width, width) + identity
            x = op(x, torch.where(applied, factor, torch.full_like(factor, identity)))
        return x

    def __call__(self, x: Tensor) -> Tensor:
        return self.apply(x)[0]

    def apply(self, x: Tensor, explain: bool = False) -> tuple[Tensor, list[Applied]]:
        """The images `x` (B, 3, H, W) in [0, 1] with their colours changed. With `explain`, also what was done to each, which
        waits for the GPU and is for a viewer, not for training."""
        batch = len(x)
        black = x.amax(1, keepdim=True) <= BLACK  # stays black: there is no colour to change where there is no imagery
        styled = torch.rand(batch, device=self.device) < self.STYLE_SHARE
        amount = torch.where(
            styled, torch.empty(batch, device=self.device).uniform_(*self.STYLE_AMOUNT), torch.zeros(batch, device=self.device)
        )
        other = torch.randperm(batch, device=self.device)  # the batch holds tiles of other projects: their colours are other environments
        filled = fill_black(x, black)  # the colours are those of the imagery: black is no colour
        x = fourier_style(filled, filled[other], random.uniform(*self.STYLE_BETA), amount)

        graded = torch.rand(batch, device=self.device) < self.LOOK_SHARE
        look = torch.randint(0, len(self.look_names), (batch,), device=self.device)
        strength = torch.where(
            graded, torch.empty(batch, device=self.device).uniform_(*self.LOOK_STRENGTH), torch.zeros(batch, device=self.device)
        )
        x = apply_luts(x, self._cubes[look], strength)

        x = self.jitter(x, 0.3, (0.15, 0.15, 0.0, 0.0))
        x = self.jitter(x, 0.3, (0.1, 0.1, 0.1, 0.03))
        noise = torch.randn_like(x) * 0.03  # on a random 20% of the samples
        x = (x + noise * (torch.rand(batch, device=self.device) < 0.2).float().view(-1, 1, 1, 1)).masked_fill(black, 0.0)
        if not explain:
            return x, []
        notes = [
            Applied(
                int(other[i]) if styled[i] else None,
                float(amount[i]),
                self.look_names[int(look[i])] if graded[i] else None,
                float(strength[i]),
            )
            for i in range(batch)
        ]
        return x, notes
