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
_VECTOR_THRESHOLDS = ("FOOTPRINT_INTERIOR", "FOOTPRINT_BORDER", "FLOW_MIN_PX", "FLOW_STEPS", "MIN_INSTANCE_AREA")


@register
class ByDataset(PredictionModel):
    """The by-dataset models: a frozen DINOv3 ViT-S/16 with a decoder trained on one dataset version."""

    key = "by-dataset"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds; the third slot is the contact dams, or the vector pull (see `channel_names`)
    grid = 512  # the decoder's output size: the maps are reduced to SIZE for the file, the buildings are found on the full maps

    def __init__(self, weights: Weights, third: str = "contact", thresholds: dict[str, float] | None = None):
        self.weights, self.third = weights, third
        # a vector model's third and fourth outputs are the x and y of the unit vector towards the building's centre, which the format has no channels for: the third slot holds how hard they pull
        # instead (1 minus the length of the vector, inside buildings), which peaks at the centre like a depth map
        if third == "vector":
            self.channel_names = {"contact": "vector pull"}
        # the workers are forked after this, so they find the settings in the module (instances() runs there)
        postprocess.THIRD = third
        for name, value in (thresholds or {}).items():
            setattr(postprocess, name, int(value) if name in ("FLOW_MIN_PX", "FLOW_STEPS", "MIN_INSTANCE_AREA") else value)

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--third", choices=["contact", "vector"], default="contact", help="what the decoder's outputs after interior and border are: the contact dams, or the x and y of the vector towards the building's centre (trained with train-hot --third)")
        parser.add_argument("--threshold", action="append", default=[], metavar="NAME=VALUE", help="a setting of inference.postprocess, e.g. FOOTPRINT_INTERIOR=0.38; repeat for several")
        parser.add_argument("--weights", required=True, help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v0.1/dinov3_decoder.pt")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        thresholds = {k: float(v) for k, v in (kv.split("=") for kv in args.threshold)}
        return cls(fetch(args.weights), args.third, thresholds)

    def load(self, device: str | None = None) -> None:
        import torch

        from predictions.models import _dinov3

        self._torch, self._net = torch, _dinov3
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self.vit = _dinov3.load_vit(self.device)
        self.decoder = _dinov3.Decoder(out=4 if self.third == "vector" else 3).to(self.device).eval()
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
        if self.third == "vector":  # the third slot holds the pull; the square root spreads it out, so the weak pull of a dark roof still shows
            length = torch.sqrt((p[:, 2:3] * 2 - 1) ** 2 + (p[:, 3:4] * 2 - 1) ** 2).clamp(max=1)
            third = F.avg_pool2d(torch.sqrt((1 - length) * p[:, :1]), 2)
        else:
            third = F.max_pool2d(p[:, 2:3], 2)
        stored = torch.cat([F.avg_pool2d(p[:, :1], 2), F.max_pool2d(p[:, 1:2], 2), third], 1).cpu().numpy()  # 2x2 mean for the interior, max for the thin channels
        assert stored.shape[-1] == SIZE
        work = torch.round(p * 255).to(torch.uint8).cpu().numpy()  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: np.ndarray) -> Instances:
        p = work.astype(np.float32) / 255
        return Instances(postprocess.instance_map(p[0], p[1], p[2:4] if self.third == "vector" else p[2]), p[0])

    def provenance(self) -> dict[str, str]:
        w = self.weights
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": "DINOv3 ViT-S/16 + decoder trained on one dataset version" + (f" ({w.subfolder})" if w.subfolder else ""),
            "postprocess": json.dumps({"file": "src/inference/postprocess.py", "commit": git_commit(Path(postprocess.__file__)), "repo": "lundaisociety/dataset-hot", "third": self.third, "thresholds": {k: getattr(postprocess, k) for k in (_VECTOR_THRESHOLDS if self.third == "vector" else _THRESHOLDS)}}),
            "score": "mean interior probability inside the instance",
        }
