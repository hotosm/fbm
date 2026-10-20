# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The by-dataset models: a frozen DINOv3 ViT and a decoder trained on one dataset version (LundAISociety/dinov3-building-segmenter-by-dataset).

The network is the training's own (`training.hot_worker.model`). The decoder predicts four maps: interior, perimeter, and the x and y of the vector from
each pixel towards its building's centre, which the vector watershed follows to find the buildings (in Rust, `geo.vectorise_maps`).
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar, Self

import numpy as np

from inference import postprocess_vector
from predictions.format import SIZE
from predictions.geo import Vectorised, vectorise_maps
from predictions.model import Instances, Prediction, PredictionModel, register
from predictions.models._common import Weights, fetch, git_commit

INSTANCES_RS = Path(__file__).resolve().parents[3] / "rust" / "src" / "instances.rs"  # the Rust port of postprocess_vector that `polygons` runs


@register
class ByDataset(PredictionModel):
    """The by-dataset models: a frozen DINOv3 ViT with a decoder trained on one dataset version."""

    key = "by-dataset"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds
    # the format has no channels for a vector: the third slot holds how hard it pulls, which peaks at a building's centre like a depth map
    channel_names: ClassVar[dict[str, str]] = {"contact": "vector pull"}
    grid = 512  # the decoder's output size: the maps are reduced to SIZE for the file, the buildings are found on the full maps
    vector_work = (2, 3)  # `work` is the decoder's maps as they are

    def __init__(self, weights: Weights, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT, encoder: str = "vits16"):
        self.weights, self.flow, self.encoder = weights, flow, encoder

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--threshold", action="append", default=[], metavar="NAME=VALUE", help="a setting of the vector watershed, e.g. footprint_interior=0.38; repeat for several")
        parser.add_argument("--encoder", choices=("vits16", "vitl16"), default="vits16", help="the frozen DINOv3 the decoder was trained on (train-hot --encoder)")
        parser.add_argument("--weights", required=True, help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v1/dinov3_decoder.pt")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(fetch(args.weights), postprocess_vector.Settings.from_pairs(args.threshold), args.encoder)

    def load(self, device: str | None = None) -> None:
        import torch

        from training.hot_worker import model as net

        self._torch, self._net = torch, net
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self.vit = net.load_vit(self.device, self.encoder)
        state = torch.load(self.weights.path, map_location=self.device)
        fine = state["up1.conv.block.0.weight"].shape[0] // 64  # 1 for a decoder of normal width, 2 for a wide one
        _, self.taps, self.dim = net.ENCODERS[self.encoder]
        assert state["projections.0.weight"].shape[1] == self.dim, f"the decoder takes {state['projections.0.weight'].shape[1]} channels, {self.encoder} has {self.dim}: pass --encoder"
        self.decoder = net.Decoder(dim=self.dim, fine=fine).to(self.device).eval()
        self.decoder.load_state_dict(state)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch, net = self._torch, self._net
        F = torch.nn.functional
        size = self.grid
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255
            xn = net.normalise(F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False))
            features = net.encode(self.vit, xn, size // 16, self.taps, self.dim)
            p = torch.sigmoid(self.decoder(features.to(torch.bfloat16), (size, size), xn).float())
        # 2x2 mean for the interior, max for the thin perimeter; the third slot is 1 minus the length of the vector inside buildings, its square root
        # spread out so the weak pull of a dark roof still shows
        length = ((p[:, 2:3] * 2 - 1) ** 2 + (p[:, 3:4] * 2 - 1) ** 2).sqrt().clamp(max=1)
        pull = F.avg_pool2d(((1 - length) * p[:, :1]).sqrt(), 2)
        stored = torch.cat([F.avg_pool2d(p[:, :1], 2), F.max_pool2d(p[:, 1:2], 2), pull], 1).cpu().numpy()
        assert stored.shape[-1] == SIZE
        work = torch.round(p * 255).to(torch.uint8).cpu().numpy()  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: np.ndarray) -> Instances:
        """The Python reference of what `polygons` does in Rust."""
        p = work.astype(np.float32) / 255
        return Instances(postprocess_vector.instance_map(p[0], p[1], p[2:4], self.flow), p[0])

    def polygons(self, work: np.ndarray, x: int, y: int) -> Vectorised:
        return vectorise_maps(work, x, y, self.flow, self.simplify_px, self.regularise)  # instances and polygons in one go in Rust, from the uint8 maps

    def provenance(self) -> dict[str, str]:
        w = self.weights
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": f"DINOv3 {'ViT-L/16' if self.encoder == 'vitl16' else 'ViT-S/16'} + decoder trained on one dataset version" + (f" ({w.subfolder})" if w.subfolder else ""),
            "postprocess": json.dumps({"file": "rust/src/instances.rs", "commit": git_commit(INSTANCES_RS), "repo": "lundaisociety/dataset-hot", "watershed": "vector", "thresholds": asdict(self.flow)}),
            "score": "mean interior probability inside the instance",
        }
