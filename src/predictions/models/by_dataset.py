# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The by-dataset models: a frozen DINOv3 ViT-S/16 and a decoder trained on one dataset version (LundAISociety/dinov3-building-segmenter-by-dataset)."""

import argparse
import json
from pathlib import Path
from typing import Self

import numpy as np

from predictions.format import SIZE
from predictions.geo import Vectorised, vectorise_maps
from predictions.model import Instances, Prediction, PredictionModel, register
from predictions.models._common import Weights, fetch, git_commit
from predictions.models.watersheds import WATERSHEDS, Vector, Watershed


@register
class ByDataset(PredictionModel):
    """The by-dataset models: a frozen DINOv3 ViT-S/16 with a decoder trained on one dataset version."""

    key = "by-dataset"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds
    grid = 512  # the decoder's output size: the maps are reduced to SIZE for the file, the buildings are found on the full maps

    def __init__(self, weights: Weights, watershed: Watershed, encoder: str = "vits16"):
        self.weights, self.watershed, self.encoder = weights, watershed, encoder
        self.channel_names = watershed.channel_names
        self.vector_work = watershed.vectors  # `work` is the decoder's maps as they are

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--watershed-version", choices=sorted(WATERSHEDS), default="vector", help="what the decoder predicts besides the interior and the perimeter, and how the buildings are found in it (train-hot trains vector; the v0.0 and v0.1 models are contact)")
        parser.add_argument("--threshold", action="append", default=[], metavar="NAME=VALUE", help="a setting of the watershed, e.g. footprint_interior=0.38 for vector; repeat for several")
        parser.add_argument("--encoder", choices=("vits16", "vitl16"), default="vits16", help="the frozen DINOv3 the decoder was trained on (train-hot --encoder)")
        parser.add_argument("--weights", required=True, help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v1/dinov3_decoder.pt")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(fetch(args.weights), WATERSHEDS[args.watershed_version].from_pairs(args.threshold), args.encoder)

    def load(self, device: str | None = None) -> None:
        import torch

        from predictions.models import _dinov3

        self._torch, self._net = torch, _dinov3
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self.vit = _dinov3.load_vit(self.device, self.encoder)
        state = torch.load(self.weights.path, map_location=self.device)
        fine = state["up1.conv.block.0.weight"].shape[0] // 64  # 2 for a decoder trained with --decoder-width wide
        dim = _dinov3.ENCODERS[self.encoder][2]
        assert state["projections.0.weight"].shape[1] == dim, f"the decoder takes {state['projections.0.weight'].shape[1]} channels, {self.encoder} has {dim}: pass --encoder"
        self.decoder = _dinov3.Decoder(dim=dim, out=self.watershed.outputs, fine=fine).to(self.device).eval()
        self.decoder.load_state_dict(state)
        self.mean = torch.tensor(_dinov3.MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_dinov3.STD, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch, net = self._torch, self._net
        F = torch.nn.functional
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255
            xn = (F.interpolate(x, size=(net.SIZE, net.SIZE), mode="bilinear", align_corners=False) - self.mean) / self.std
            p = torch.sigmoid(self.decoder(net.encode(self.vit, xn, self.encoder).to(torch.bfloat16), (net.SIZE, net.SIZE), xn).float())
        stored = torch.cat([F.avg_pool2d(p[:, :1], 2), F.max_pool2d(p[:, 1:2], 2), self.watershed.third_channel(p)], 1).cpu().numpy()  # 2x2 mean for the interior, max for the thin channels
        assert stored.shape[-1] == SIZE
        work = torch.round(p * 255).to(torch.uint8).cpu().numpy()  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: np.ndarray) -> Instances:
        p = work.astype(np.float32) / 255
        return Instances(self.watershed.instances(p), p[0])

    def polygons(self, work: np.ndarray, x: int, y: int) -> Vectorised:
        if isinstance(self.watershed, Vector):  # instances and polygons in one go in Rust, from the uint8 maps
            return vectorise_maps(work, x, y, self.watershed.flow, self.simplify_px, self.regularise)
        return super().polygons(work, x, y)

    def provenance(self) -> dict[str, str]:
        w, code = self.weights, Path(self.watershed.module.__file__)
        file = f"src/inference/{code.name}"
        if isinstance(self.watershed, Vector):  # the Rust port is what runs (`polygons`)
            file, code = "rust/src/instances.rs", Path(__file__).resolve().parents[3] / "rust" / "src" / "instances.rs"
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": f"DINOv3 {'ViT-L/16' if self.encoder == 'vitl16' else 'ViT-S/16'} + decoder trained on one dataset version" + (f" ({w.subfolder})" if w.subfolder else ""),
            "postprocess": json.dumps({"file": file, "commit": git_commit(code), "repo": "lundaisociety/dataset-hot", "watershed": self.watershed.name, "thresholds": self.watershed.settings()}),
            "score": "mean interior probability inside the instance",
        }
