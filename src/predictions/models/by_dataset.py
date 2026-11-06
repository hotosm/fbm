"""The by-dataset models: a frozen DINOv3 encoder (a ViT, or a ConvNeXt) and a decoder trained on one dataset version (LundAISociety/dinov3-building-segmenter-by-dataset).

The network is the training's own (`training.hot_worker.model`). Which encoder, how many maps and how the buildings are found follow from the weights: the model card
(`config.json`, next to them on the hub) names the encoder and what the decoder predicts, and `watersheds.kind_of` turns that into a `Watershed` (contact dams, a depth, or the
vector towards the building centre, the kind of every model since v0.2-vector). Settings are the ones published with the model (`postprocess.json`), then
`--threshold`. A model of a new kind needs a `Watershed` subclass and, for another network, its own `PredictionModel`.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import NDArray

from predictions.encoders import Json, encoder_of, output_text
from predictions.format import SIZE
from predictions.geo import Vectorised
from predictions.model import Instances, Prediction, PredictionModel, Work, register
from predictions.models._common import Weights, fetch, git_commit, hf_hub_download
from predictions.watersheds import WATERSHEDS, Vector, Watershed, kind_of, pool2

if TYPE_CHECKING:
    from torch import Tensor


def sidecar(weights: Weights, name: str) -> dict[str, Json]:
    """A json file that was uploaded next to the weights (config.json, postprocess.json), or {} when there is none."""
    if weights.repo == "unpublished":
        return _read(weights.path.with_name(name))
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return _read(
            Path(
                hf_hub_download(
                    weights.repo,
                    f"{weights.subfolder}/{name}" if weights.subfolder else name,
                    revision=weights.revision,
                )
            )
        )
    except EntryNotFoundError:
        return {}


def _read(path: Path) -> dict[str, Json]:
    loaded: Json = json.loads(path.read_text()) if path.exists() else {}
    return loaded if isinstance(loaded, dict) else {}


def _int(card: dict[str, Json], key: str) -> int:
    value = card.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def published_settings(weights: Weights) -> dict[str, float]:
    """The watershed settings a model was published with (`settings_used` of its postprocess.json: the tuned ones), by lower-case name; {} when it has none."""
    used = sidecar(weights, "postprocess.json").get("settings_used")
    return {k.lower(): float(v) for k, v in used.items() if isinstance(v, int | float)} if isinstance(used, dict) else {}


@register
class ByDataset(PredictionModel):
    """The by-dataset models: a frozen DINOv3 ViT with a decoder trained on one dataset version."""

    key = "by-dataset"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds
    grid = 512  # the decoder's output size: the maps are reduced to SIZE for the file, the buildings are found on the full maps

    def __init__(self, weights: Weights, pairs: Sequence[str] = ()) -> None:
        self.weights = weights
        self.card = sidecar(weights, "config.json")
        default = WATERSHEDS[kind_of(output_text(self.card))].from_pairs([])
        size = _int(self.card, "img_size") or self.grid
        if isinstance(default, Vector) and size != self.grid:
            default = Vector(default.flow.scaled(size))  # the defaults, as for the model's own maps
        given = {k.strip().lower(): float(v) for k, v in (pair.split("=") for pair in pairs)}
        published = {k: v for k, v in published_settings(weights).items() if k in default.settings()}
        # in px of the model's own maps, as the training's sweep gives them
        self.watershed: Watershed = default.with_settings({**published, **given})
        # the maps are enlarged to self.grid below, and so are the lengths and areas
        if isinstance(self.watershed, Vector) and size != self.grid:
            self.watershed = Vector(self.watershed.flow.scaled(self.grid, size))
        self.channel_names = self.watershed.channel_names
        self.vector_work = (2, 3) if self.watershed.outputs == 4 else None  # `work` is the decoder's maps as they are

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--threshold",
            action="append",
            default=[],
            metavar="NAME=VALUE",
            help="a setting of the watershed, e.g. footprint_interior=0.38; repeat for several. Without it the model's published settings are used",
        )
        parser.add_argument(
            "--weights",
            required=True,
            help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/dinov3-building-segmenter-by-dataset/v1/dinov3_decoder.pt",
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
        self.encoder_spec = encoder_of(self.card)
        self.out_size = _int(self.card, "img_size") or 512  # the decoder's output
        self.vit_size = _int(self.card, "vit_size") or self.out_size  # what the backbone sees
        spec = self.encoder_spec
        if spec.convolutional:
            convnet = net.load_convnext(self.device, spec.repo)
            # the four stages, the deepest first
            self.encode: Callable[[Tensor], Tensor | list[Tensor]] = lambda xs: net.encode_stages(convnet, xs)
        else:
            vit = net.load_vit(self.device, spec.taps, spec.repo)  # a ViT without the blocks after the last tap
            self.encode = lambda xs: net.encode(vit, xs, self.vit_size // 16, spec.taps, spec.dim).to(torch.bfloat16)
        state = torch.load(self.weights.path, map_location=self.device)
        channels = state["projections.0.weight"].shape[1]
        assert channels == spec.dim, f"the decoder takes {channels} channels in its first map, {spec.repo} gives {spec.dim}"
        self.decoder = net.Decoder.from_state(state).to(self.device).eval()  # the widths and the number of maps come from the weights
        outputs = state["head.weight"].shape[0]
        assert outputs == self.watershed.outputs, (
            f"the decoder predicts {outputs} maps, the {self.watershed.name} watershed takes {self.watershed.outputs}: check the model card's output line"
        )
        self.mean = torch.tensor(self.encoder_spec.mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.encoder_spec.std, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch

        F = torch.nn.functional
        size = self.out_size
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            xn = (F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False) - self.mean) / self.std
            # as in training (Networks.logits): the encoder sees the image at img_size resized to vit_size
            xs = xn if self.vit_size == size else F.interpolate(xn, size=(self.vit_size,) * 2, mode="bilinear", align_corners=False)
            p = torch.sigmoid(self.decoder(self.encode(xs), (size, size), xn).float())
        if size != self.grid:  # a model trained with --img-size 256: the watershed and the file expect self.grid (512) px maps
            p = F.interpolate(p, size=(self.grid, self.grid), mode="bilinear", align_corners=False)
        maps = p.cpu().numpy()
        # 2x2 mean for the interior, max for the thin perimeter, and whatever the watershed keeps in the third slot
        stored = np.concatenate(
            [
                pool2(maps[:, :1], "mean"),
                pool2(maps[:, 1:2], "max"),
                self.watershed.third_channel(maps),
            ],
            1,
        )
        assert stored.shape[-1] == SIZE
        work = np.rint(maps * 255).astype(np.uint8)  # 8 bits are enough for thresholds and keep what goes to the workers small
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)}, work)

    def instances(self, work: Work) -> Instances:
        """The Python reference of what `polygons` does."""
        p = work.astype(np.float32) / np.float32(255)
        return Instances(self.watershed.instances(p), p[0])

    def polygons(self, work: Work, x: int, y: int) -> Vectorised:
        return self.watershed.polygons(
            np.ascontiguousarray(work, np.uint8),
            x,
            y,
            self.simplify_px,
            self.regularise,
        )

    def provenance(self) -> dict[str, str]:
        w = self.weights
        code = self.watershed.code
        return {
            "repo": w.repo,
            "revision": w.revision,
            "description": f"{self.encoder_spec.repo.split('/')[-1]} + decoder trained on one dataset version"
            + (f" ({w.subfolder})" if w.subfolder else ""),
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
