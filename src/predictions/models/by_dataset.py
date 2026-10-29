"""The by-dataset models: a frozen DINOv3 ViT and a decoder trained on one dataset version (LundAISociety/dinov3-building-segmenter-by-dataset).

The network is the training's own (`training.hot_worker.model`). The decoder predicts four maps: interior, perimeter, and the x and y of the vector from
each pixel towards its building's centre, which the vector watershed follows to find the buildings (in Rust, `geo.vectorise_maps`).
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar, NotRequired, Self, TypedDict

import numpy as np
from numpy.typing import NDArray

from inference import postprocess_vector
from predictions.format import SIZE
from predictions.geo import Vectorised, vectorise_maps
from predictions.model import Instances, Prediction, PredictionModel, Work, register
from predictions.models._common import Weights, fetch, git_commit, hf_hub_download


class RunConfig(TypedDict):
    """The keys of a run's config.json that the prediction reads (an older run has fewer of them)."""

    encoder: NotRequired[str]
    taps: NotRequired[str]  # "2,5,8,11"
    img_size: NotRequired[int]
    vit_size: NotRequired[int | None]
    token_pool: NotRequired[int]
    decoder_trunk: NotRequired[int]
    decoder_fusion: NotRequired[str]
    decoder_conv: NotRequired[str]
    decoder_norm: NotRequired[str]
    decoder_act: NotRequired[str]
    decoder_convs: NotRequired[int]
    decoder_out: NotRequired[str]


def run_config(weights: Weights) -> RunConfig:
    """The config.json the training run uploaded next to its dinov3_decoder.pt (train-hot writes it, cli.py), or {} when there is none."""
    if weights.repo == "unpublished":
        path = weights.path.with_name("config.json")
        return json.loads(path.read_text()) if path.exists() else {}
    from huggingface_hub.errors import EntryNotFoundError

    try:
        name = f"{weights.subfolder}/config.json" if weights.subfolder else "config.json"
        return json.loads(Path(hf_hub_download(weights.repo, name, revision=weights.revision)).read_text())
    except EntryNotFoundError:
        return {}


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

    def __init__(self, weights: Weights, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT, encoder: str | None = None) -> None:
        self.weights, self.flow, self.encoder = weights, flow, encoder

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--threshold", action="append", default=[], metavar="NAME=VALUE", help="a setting of the vector watershed, e.g. footprint_interior=0.38; repeat for several")
        parser.add_argument("--encoder", choices=("vits16", "vitl16", "vits16plus", "convnext-tiny", "convnext-small"), default=None,
                            help="the frozen DINOv3 the decoder was trained on (train-hot --encoder); default: the run's config.json, else vits16")
        parser.add_argument("--weights", required=True, help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v1/dinov3_decoder.pt")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(fetch(args.weights), postprocess_vector.Settings.from_pairs(args.threshold), args.encoder)

    def load(self, device: str | None = None) -> None:
        import torch

        from training.hot_worker import model as net
        from training.hot_worker.config import ENCODERS

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        cfg = run_config(self.weights)  # the training run's config.json next to the weights: the architecture; {} for the older models without one
        self.encoder = self.encoder or cfg.get("encoder", "vits16")
        _, default_taps, self.dim = ENCODERS[self.encoder]
        taps = cfg.get("taps")
        self.taps = tuple(int(t) for t in taps.split(",")) if taps else default_taps
        self.out_size = cfg.get("img_size", 512)  # the decoder's output
        self.vit_size = cfg.get("vit_size") or self.out_size  # what the backbone sees
        self.token_pool = cfg.get("token_pool", -1)
        self.vit = net.load_vit(self.device, self.encoder, self.taps)  # a ViT without the blocks after the last tap
        state = torch.load(self.weights.path, map_location=self.device)
        first = self.dim if isinstance(self.dim, int) else self.dim[self.taps[0]]
        assert state["projections.0.weight"].shape[1] == first, f"the decoder takes {state['projections.0.weight'].shape[1]} channels, {self.encoder} has {first}: pass --encoder"
        self.decoder = net.Decoder.from_state(state, cfg).to(self.device).eval().fold_norms()  # widths from the weights, the rest from config.json

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch

        from training.hot_worker import model as net

        F = torch.nn.functional
        size = self.out_size
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            xn = net.normalise(F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False))
            # as in training (Networks.logits): the backbone sees the image at img_size resized to vit_size
            xs = xn if self.vit_size == size else F.interpolate(xn, size=(self.vit_size,) * 2, mode="bilinear", align_corners=False)
            features = net.encode(self.vit, xs, self.vit_size // 16, self.taps, self.dim, self.token_pool)
            features = features.to(torch.bfloat16) if isinstance(features, torch.Tensor) else [f.to(torch.bfloat16) for f in features]
            p = torch.sigmoid(self.decoder(features, (size, size), xn).float())
        if size != self.grid:  # a model trained with --img-size 256: the watershed and the file expect self.grid (512) px maps
            p = F.interpolate(p, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        # 2x2 mean for the interior, max for the thin perimeter; the third slot is 1 minus the length of the vector inside buildings, its square root
        # spread out so the weak pull of a dark roof still shows
        length = ((p[:, 2:3] * 2 - 1) ** 2 + (p[:, 3:4] * 2 - 1) ** 2).sqrt().clamp(max=1)
        pull = F.avg_pool2d(((1 - length) * p[:, :1]).sqrt(), 2)
        stored = torch.cat([F.avg_pool2d(p[:, :1], 2), F.max_pool2d(p[:, 1:2], 2), pull], 1).cpu().numpy()
        assert stored.shape[-1] == SIZE
        work = torch.round(p * 255).to(torch.uint8).cpu().numpy()  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: Work) -> Instances:
        """The Python reference of what `polygons` does in Rust."""
        p = work.astype(np.float32) / 255
        return Instances(postprocess_vector.instance_map(p[0], p[1], p[2:4], self.flow), p[0])

    def polygons(self, work: Work, x: int, y: int) -> Vectorised:
        return vectorise_maps(np.ascontiguousarray(work, np.uint8), x, y, self.flow, self.simplify_px, self.regularise)  # instances and polygons in one go in Rust, from the uint8 maps

    def provenance(self) -> dict[str, str]:
        w = self.weights
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": f"DINOv3 {self.encoder} + decoder trained on one dataset version" + (f" ({w.subfolder})" if w.subfolder else ""),
            "postprocess": json.dumps({"file": "rust/src/instances.rs", "commit": git_commit(INSTANCES_RS), "repo": "lundaisociety/dataset-hot", "watershed": "vector", "thresholds": asdict(self.flow)}),
            "score": "mean interior probability inside the instance",
        }
