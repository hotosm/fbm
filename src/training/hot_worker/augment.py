"""GPU augmentation of a batch in [0, 1].

The geometry (one of the 8 symmetries of the square) changes the image and the targets together. The colour and noise only
change the image. The sampling of the colour ops follows kornia's ColorJitter, in plain torch. Crops, zooming out, shifts and
turns by any angle are made before, from the map around the tile (`windows`).
"""

import torch
import torch.nn.functional as F
from torch import Tensor

# The 8 symmetries of the square (the group D4) as 2x2 matrices: a rotation by k * 90 degrees after an optional flip of x.
D4 = [[[c * (-1 if flip else 1), -s], [s * (-1 if flip else 1), c]] for flip in (0, 1) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]


def warp(x: Tensor, y: Tensor, scale: Tensor, offset: Tensor, symmetry: Tensor) -> tuple[Tensor, Tensor]:
    """Sample a window of the images `x` (B, 3, S, S) and the targets `y` (B, 4 or more, S, S) onto an S x S grid.
    Channels after the fourth, such as a mask, are sampled like the others and not turned.

    scale (B,): the window's side as a share of the image's; offset (B, 2): its centre in [-1, 1]; symmetry (B, 2, 2): one
    of D4. The image is sampled bilinear, the soft targets nearest, as kornia does for masks.
    """
    batch, size = len(x), x.shape[-1]
    matrix = symmetry * scale.view(batch, 1, 1)
    grid = F.affine_grid(torch.cat([matrix, offset.unsqueeze(2)], 2), [batch, 1, size, size], align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="border", align_corners=False)
    # A vector sampled from the source points the source's way: turn it by the inverse (the transpose) of the symmetry.
    # The scale does not change a unit vector.
    vx, vy = y[:, 2] * 2 - 1, y[:, 3] * 2 - 1
    sym = symmetry
    turned_x = sym[:, 0, 0].view(batch, 1, 1) * vx + sym[:, 1, 0].view(batch, 1, 1) * vy
    turned_y = sym[:, 0, 1].view(batch, 1, 1) * vx + sym[:, 1, 1].view(batch, 1, 1) * vy
    return x, torch.cat([y[:, :2], torch.stack([(turned_x + 1) / 2, (turned_y + 1) / 2], 1), y[:, 4:]], 1)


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


class Augment:
    """Crop + symmetry on the image and targets, colour jitter and noise on the image."""

    def __init__(self, device: torch.device, compiled: bool = True) -> None:
        self.device = device
        d4 = torch.tensor(D4, dtype=torch.float32, device=device)
        # (op, the factor that leaves the image as it is), in the order brightness, contrast, saturation, hue
        ops = [(brightness, 1.0), (contrast, 1.0), (saturation, 1.0), (hue, 0.0)]
        self._ops = [(torch.compile(op) if compiled else op, identity) for op, identity in ops]

        def geometry(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
            """A random symmetry of the square for each sample."""
            batch = len(x)
            symmetry = d4[torch.randint(0, len(D4), (batch,), device=device)]
            return warp(x, y, torch.ones(batch, device=device), torch.zeros(batch, 2, device=device), symmetry)

        self.geometry = torch.compile(geometry) if compiled else geometry

    def jitter(self, x: Tensor, p: float, widths: tuple[float, float, float, float]) -> Tensor:
        """ColorJitter(brightness, contrast, saturation, hue) on a random share p of the samples, the ops in a random order.
        A width of 0 leaves that op out."""
        batch = len(x)
        applied = torch.rand(batch, device=self.device) < p
        for i in torch.randperm(len(self._ops)).tolist():
            width = widths[i]
            if not width:
                continue
            op, identity = self._ops[i]
            factor = torch.empty(batch, device=self.device).uniform_(-width, width) + identity
            x = op(x, torch.where(applied, factor, torch.full_like(factor, identity)))
        return x

    def photo(self, x: Tensor) -> Tensor:
        x = self.jitter(x, 0.3, (0.15, 0.15, 0.0, 0.0))
        x = self.jitter(x, 0.3, (0.1, 0.1, 0.1, 0.03))
        noise = torch.randn_like(x) * 0.03  # on a random 20% of the samples
        return x + noise * (torch.rand(len(x), device=self.device) < 0.2).float().view(-1, 1, 1, 1)

    def __call__(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        x, y = self.geometry(x, y)
        return self.photo(x), y
