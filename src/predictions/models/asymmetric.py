"""The asymmetric-loss model (LundAISociety/dinov3-asymmetric-building-segmenter): a frozen DINOv3 ViT-S/16 and a decoder trained with the relaxed asymmetric loss.

It is not the by-dataset network: the four tapped blocks are projected and summed (not fused one after the other), there are no raw-image skips, and the tile goes through
the encoder at 512 px but the decoder answers at the tile's own 256 px. It predicts interior, perimeter and contact dams, so the buildings are found by the contact watershed.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import NDArray

from predictions.format import SIZE
from predictions.model import Instances, Maps, Prediction, PredictionModel, add_threshold_argument, register, thresholds_of
from predictions.models._common import Weights, fetch, git_commit
from predictions.watersheds import Contact

if TYPE_CHECKING:
    from torch import nn

TAPS = (2, 5, 8, 11)
DIM, HIDDEN = 384, 128
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _decoder() -> "nn.Module":
    """The decoder, with the keys of the checkpoint's state dict. Built here, not at import, so torch is not imported before the workers exist."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, o), o),
            nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, o), o),
        )

    class Unit(nn.Module):  # relu(x + conv-norm-relu-conv-norm(x))
        def __init__(self, c: int) -> None:
            super().__init__()
            self.block = block(c, c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(x + self.block(x))

    class Shortcut(nn.Module):  # a conv block with a 1x1 shortcut
        def __init__(self, i: int, o: int) -> None:
            super().__init__()
            self.block = block(i, o)
            self.shortcut = nn.Conv2d(i, o, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.block(x) + self.shortcut(x))

    class Up(nn.Module):  # x2 bilinear, then a conv block
        def __init__(self, i: int, o: int) -> None:
            super().__init__()
            self.conv = Shortcut(i, o)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))

    class Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projections = nn.ModuleList(nn.Conv2d(DIM, HIDDEN, 1, bias=False) for _ in TAPS)
            self.fusion_blocks = nn.ModuleList(Unit(HIDDEN) for _ in TAPS)
            self.trunk = nn.ModuleList(Unit(HIDDEN) for _ in range(2))
            self.up1, self.up2, self.final_up, self.head = Up(HIDDEN, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, 3, 1)

        def forward(self, features: torch.Tensor) -> torch.Tensor:  # (B, 4, 384, g, g) -> (B, 3, 8 g, 8 g) logits
            y = torch.zeros(0)
            for fused, project, f in zip(self.fusion_blocks, self.projections, features.unbind(1), strict=True):
                z = fused(project(f))
                y = z if y.numel() == 0 else y + z
            for unit in self.trunk:
                y = unit(y)
            return self.head(self.final_up(self.up2(self.up1(y))))

    return Decoder()


@register
class Asymmetric(PredictionModel):
    """The asymmetric-loss model: a frozen DINOv3 ViT-S/16 and a decoder trained with the relaxed asymmetric loss."""

    key = "asymmetric"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds
    grid = 512  # the contact watershed is set for 512 px maps: the stored channels are enlarged to this to find the buildings
    out_size = SIZE  # the decoder answers at the tile's own px

    def __init__(self, weights: Weights, pairs: Sequence[str] = ()) -> None:
        self.watershed = Contact().with_settings(thresholds_of(pairs))
        self.weights = weights

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        add_threshold_argument(parser)
        parser.add_argument(
            "--weights",
            required=True,
            help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/hot-models/asym/decoder.pt",
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(fetch(args.weights), args.threshold)

    def load(self, device: str | None = None) -> None:
        import torch

        from training.hot_worker import model as net

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.vit = net.load_vit(self.device, TAPS)  # the tile goes through the encoder at 512 px
        self.decoder = _decoder()
        self.decoder.load_state_dict(torch.load(self.weights.path, map_location="cpu"))
        self.decoder.to(self.device).eval()
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch
        import torch.nn.functional as F

        from training.hot_worker import model as net

        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            xn = (x - self.mean) / self.std
            features = net.encode(self.vit, F.interpolate(xn, scale_factor=2, mode="bilinear"), xn.shape[-1] * 2 // 16, TAPS, DIM)
            maps = torch.sigmoid(self.decoder(features.float()).float()).cpu().numpy()
        return Prediction({c: maps[:, i] for i, c in enumerate(self.channels)})

    def instances(self, maps: Maps) -> Instances:
        decoded = self.watershed.decoded(maps, maps.shape[-1] * self.grid // SIZE).astype(np.float32) / np.float32(255)
        return Instances(self.watershed.instances(decoded), decoded[0])

    def provenance(self) -> dict[str, str]:
        code = self.watershed.code
        return {
            "repo": self.weights.repo,
            "revision": self.weights.revision,
            "description": "DINOv3 ViT-S/16 + decoder trained with the relaxed asymmetric loss",
            "postprocess": json.dumps(
                {
                    "file": str(code.relative_to(Path(__file__).resolve().parents[3])),
                    "commit": git_commit(code),
                    "repo": "lundaisociety/dataset-hot",
                    "watershed": self.watershed.name,
                    "thresholds": self.watershed.settings(),
                }
            ),
            "score": "mean interior probability inside the instance",
        }
