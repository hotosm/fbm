"""dinov3-hot v5 (github.com/lundaisociety/dinov3-hot): a frozen DINOv3 ViT-L/16 and a UperNet decoder, trained on the original dataset (hotosm/vhr-building-segmentation).

The tile goes through the encoder at its own 256 px; four blocks are tapped (with the final LayerNorm), made a pyramid by learned up- and downsampling, and decoded to mask, boundary and signed distance. The buildings are found
by a watershed from the maxima of the distance (`inference.postprocess_distance`, from `dinov3_hot.infer.instance_separate`). The distance is stored as (d + 1) / 2, like every signed channel. Needs scipy and scikit-image (`uv run --with ...`).
Weights: the trained part of the checkpoint (decoder, pyramid and head), as `hot-models/hotv5/decoder.pt`; the encoder is the public one.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import NDArray

from predictions.model import Instances, Maps, Prediction, PredictionModel, add_threshold_argument, register, thresholds_of
from predictions.models._common import Weights, fetch, git_commit
from predictions.watersheds import Distance

if TYPE_CHECKING:
    from torch import nn

ENCODER = "facebook/dinov3-vitl16-pretrain-lvd1689m"
TAPS = (5, 11, 17, 23)
DIM, CHANNELS = 1024, 512
MEAN, STD = (
    (0.4296737853453577, 0.4001659668453235, 0.34333372802741474),
    (0.2056069389373208, 0.16738555558380538, 0.1598986422586595),
)  # of the training set (norm_stats.json)
POOL_SCALES = (1, 2, 3, 6)
PREFIX = "net."  # of the keys in the checkpoint


def _decoder() -> "nn.Module":
    """The pyramid, the UperNet decoder and the head, with the keys of the checkpoint (without `net.`). Built here, not at import, so torch is not imported before the workers exist."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Conv(nn.Module):  # conv, batch norm, relu
        def __init__(self, i: int, o: int, k: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(i, o, k, padding=k // 2, bias=False)
            self.norm = nn.BatchNorm2d(o)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.norm(self.conv(x)))

    class Pool(
        nn.Module
    ):  # adaptive average pooling; MPS cannot do it when the map is not a multiple of the output, and the map here is tiny
        def __init__(self, size: int) -> None:
            super().__init__()
            self.size = size

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.adaptive_avg_pool2d(x.cpu(), self.size).to(x.device)

    class Pyramid(nn.Module):  # the four equally large maps of the ViT to scales 4, 2, 1 and 1/2
        def __init__(self) -> None:
            super().__init__()
            self.fpn1 = nn.Sequential(
                nn.ConvTranspose2d(DIM, DIM // 2, 2, 2), nn.BatchNorm2d(DIM // 2), nn.GELU(), nn.ConvTranspose2d(DIM // 2, DIM // 4, 2, 2)
            )
            self.fpn2 = nn.Sequential(nn.ConvTranspose2d(DIM, DIM // 2, 2, 2))
            self.fpn4 = nn.MaxPool2d(2, 2)

        def forward(self, f: list[torch.Tensor]) -> list[torch.Tensor]:
            return [self.fpn1(f[0]), self.fpn2(f[1]), f[2], self.fpn4(f[3])]

    class UperNet(
        nn.Module
    ):  # pooling pyramid on the deepest map, feature pyramid on the others (align_corners, as the checkpoint was trained)
        def __init__(self, dims: list[int]) -> None:
            super().__init__()
            self.psp_modules = nn.ModuleList(nn.Sequential(Pool(s), Conv(dims[-1], CHANNELS, 1)) for s in POOL_SCALES)
            self.bottleneck = Conv(dims[-1] + len(POOL_SCALES) * CHANNELS, CHANNELS, 3)
            self.lateral_convs = nn.ModuleList(Conv(d, CHANNELS, 1) for d in dims[:-1])
            self.fpn_convs = nn.ModuleList(Conv(CHANNELS, CHANNELS, 3) for _ in dims[:-1])
            self.fpn_bottleneck = Conv(len(dims) * CHANNELS, CHANNELS, 3)

        def forward(self, f: list[torch.Tensor]) -> torch.Tensor:
            def resize(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
                return F.interpolate(x, size=like.shape[2:], mode="bilinear", align_corners=True)

            top = f[-1]
            psp = self.bottleneck(torch.cat([top, *(resize(m(top), top) for m in self.psp_modules)], 1))
            laterals = [lateral(x) for lateral, x in zip(self.lateral_convs, f[:-1], strict=True)] + [psp]
            for i in range(len(laterals) - 1, 0, -1):
                laterals[i - 1] = laterals[i - 1] + resize(laterals[i], laterals[i - 1])
            outs = [conv(x) for conv, x in zip(self.fpn_convs, laterals[:-1], strict=True)] + [laterals[-1]]
            return self.fpn_bottleneck(torch.cat([outs[0], *(resize(o, outs[0]) for o in outs[1:])], 1))

    class Decoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pyramid = Pyramid()
            self.decoder = UperNet([DIM // 4, DIM // 2, DIM, DIM])
            self.head = nn.Conv2d(CHANNELS, 3, 1)

        def forward(self, features: torch.Tensor, size: int) -> torch.Tensor:  # (B, 4, DIM, g, g) -> (B, 3, size, size) logits
            decoded = self.decoder(self.pyramid(list(features.unbind(1))))
            return F.interpolate(self.head(decoded), size=(size, size), mode="bilinear", align_corners=False)

    return Decoder()


@register
class HotV5(PredictionModel):
    """dinov3-hot v5: DINOv3 ViT-L/16 and a UperNet decoder with a mask, a boundary and a signed distance head."""

    key = "hotv5"
    channels = ("mask", "boundary", "distance")

    def __init__(self, weights: Weights, pairs: Sequence[str] = ()) -> None:
        self.weights = weights
        self.watershed = Distance().with_settings(thresholds_of(pairs))

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        add_threshold_argument(parser)
        parser.add_argument(
            "--weights",
            required=True,
            help="the trained part: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/hot-models/hotv5/decoder.pt",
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
        self.vit = net.load_vit(self.device, TAPS, ENCODER)
        state = torch.load(self.weights.path, map_location="cpu")
        self.decoder = _decoder()
        self.decoder.load_state_dict({k.removeprefix(PREFIX): v for k, v in state.items()})
        self.decoder.to(self.device).eval()
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch

        from training.hot_worker import model as net

        size = tiles.shape[1]
        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            features = net.encode(self.vit, (x - self.mean) / self.std, size // 16, TAPS, DIM).float()
            logits = self.decoder(features, size).float()
            maps = (
                torch.stack([torch.sigmoid(logits[:, 0]), torch.sigmoid(logits[:, 1]), (torch.tanh(logits[:, 2]) + 1) / 2], 1).cpu().numpy()
            )
        return Prediction({c: maps[:, i] for i, c in enumerate(self.channels)})

    def instances(self, maps: Maps) -> Instances:
        return Instances(self.watershed.instances(maps), maps[0])

    def provenance(self) -> dict[str, str]:
        code = self.watershed.code
        post = {
            "file": str(code.relative_to(Path(__file__).resolve().parents[3])),
            "commit": git_commit(code),
            "repo": "lundaisociety/dataset-hot",
            "watershed": self.watershed.name,
            "thresholds": self.watershed.settings(),
        }
        return {
            "repo": self.weights.repo,
            "revision": self.weights.revision,
            "description": "DINOv3 ViT-L/16 + UperNet (dinov3-hot v5), trained on the original dataset",
            "postprocess": json.dumps(post),
            "score": "mean mask probability inside the instance",
        }
