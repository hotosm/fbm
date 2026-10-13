# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The by-dataset models: a frozen DINOv3 ViT-S/16 and a decoder trained on one dataset version (LundAISociety/dinov3-building-segmenter-by-dataset)."""

import argparse
import json
from pathlib import Path
from typing import Self

import numpy as np

import inference.postprocess as postprocess
from predictions.format import SIZE
from predictions.model import Instances, Prediction, PredictionModel, register
from predictions.models._common import Weights, fetch, git_commit

_THRESHOLDS = ("INTERIOR_THRESH", "CONTACT_THRESH", "FOOTPRINT_INTERIOR", "FOOTPRINT_BORDER", "FOOTPRINT_CONTACT", "MIN_INSTANCE_AREA", "SEAM_WEIGHT")


@register
class ByDataset(PredictionModel):
    """The by-dataset models: a frozen DINOv3 ViT-S/16 with a decoder trained on one dataset version."""

    key = "by-dataset"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds
    grid = 512  # the decoder's output size: the maps are reduced to SIZE for the file, the buildings are found on the full maps

    def __init__(self, weights: Weights):
        self.weights = weights

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--weights", required=True, help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v0.1/dinov3_decoder.pt")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(fetch(args.weights))

    def load(self, device: str | None = None) -> None:
        import torch

        from predictions.models import _dinov3

        self._torch, self._net = torch, _dinov3
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self.vit = _dinov3.load_vit(self.device)
        self.decoder = _dinov3.Decoder().to(self.device).eval()
        self.decoder.load_state_dict(torch.load(self.weights.path, map_location=self.device))
        self.mean = torch.tensor(_dinov3.MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(_dinov3.STD, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch, net = self._torch, self._net
        F = torch.nn.functional
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255
            xn = (F.interpolate(x, size=(net.SIZE, net.SIZE), mode="bilinear", align_corners=False) - self.mean) / self.std
            p = torch.sigmoid(self.decoder(net.encode(self.vit, xn).to(torch.bfloat16), (net.SIZE, net.SIZE), xn).float())
        stored = torch.cat([F.avg_pool2d(p[:, :1], 2), F.max_pool2d(p[:, 1:], 2)], 1).cpu().numpy()  # 2x2 mean for the interior, max for the thin channels
        assert stored.shape[-1] == SIZE
        work = torch.round(p * 255).to(torch.uint8).cpu().numpy()  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: np.ndarray) -> Instances:
        p = work.astype(np.float32) / 255
        return Instances(postprocess.instance_map(p[0], p[1], p[2]), p[0])

    def provenance(self) -> dict[str, str]:
        w = self.weights
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": "DINOv3 ViT-S/16 + decoder trained on one dataset version" + (f" ({w.subfolder})" if w.subfolder else ""),
            "postprocess": json.dumps({"file": "src/inference/postprocess.py", "commit": git_commit(Path(postprocess.__file__)), "repo": "lundaisociety/dataset-hot", "thresholds": {k: getattr(postprocess, k) for k in _THRESHOLDS}}),
            "score": "mean interior probability inside the instance",
        }
