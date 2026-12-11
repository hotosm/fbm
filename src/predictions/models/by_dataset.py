"""The by-dataset models: a frozen DINOv3 encoder (a ViT, a ConvNeXt, or one of each) and a decoder trained on one dataset version (LundAISociety/hot-models).

The network is the training's own (`training.hot_worker.model`). Which encoder, how many maps and how the buildings are found follow from the weights: the model card
(`config.json`, next to them on the hub) names the encoder and what the decoder predicts, and `watersheds.kind_of` turns that into a `Watershed` (contact dams, a depth, or the
vector towards the building centre, the kind of every model since v0.2-vector, with the perimeter map or without it). Settings are the ones published with the model (`postprocess.json`), then
`--threshold`. A model of a new kind needs a `Watershed` subclass and, for another network, its own `PredictionModel`.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import NDArray

from inference.postprocess_vector import REFERENCE_GRID
from predictions.encoders import Json, encoder_of, output_text
from predictions.format import SIZE
from predictions.model import Instances, Maps, Prediction, PredictionModel, add_threshold_argument, register, thresholds_of
from predictions.models._common import Weights, fetch, git_commit, hf_hub_download
from predictions.watersheds import WATERSHEDS, Vector, Watershed, kind_of

if TYPE_CHECKING:
    from torch import Tensor

    from training.hot_worker.model import ResNet


def encoder_file(weights: Weights) -> Path:
    """The weights of a trained ConvNeXt, next to the decoder's: `decoder` in the file's name becomes `encoder` (decoder.pt, dinov3_decoder_best.pt), in the same
    folder, on disk or on the hub at the commit of the decoder."""
    name = weights.path.name.replace("decoder", "encoder")
    if weights.repo == "unpublished":
        return weights.path.with_name(name)
    return Path(hf_hub_download(weights.repo, f"{weights.subfolder}/{name}" if weights.subfolder else name, revision=weights.revision))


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
    grid = 512  # px of the maps the buildings are found on: the model's own for a vector model (set in __init__), 512 for the older kinds, whose maps are enlarged to it

    def __init__(self, weights: Weights, pairs: Sequence[str] = ()) -> None:
        self.weights = weights
        self.card = sidecar(weights, "config.json")
        default = WATERSHEDS[kind_of(output_text(self.card))].from_pairs([])
        size = _int(self.card, "img_size") or self.grid
        if isinstance(default, Vector):
            # the vector watershed finds the buildings on the model's own maps: enlarged to 512 px first it took 12x the time (49 ms against 4 ms a tile) for the same panoptic quality
            self.grid = size
            default = default.at_size(size)  # the defaults, as for the model's own maps
        given = thresholds_of(pairs)
        published = {k: v for k, v in published_settings(weights).items() if k in default.settings()}
        # in px of the model's own maps, as the training's sweep gives them
        self.watershed: Watershed = default.with_settings({**published, **given})
        self.simplify_px = PredictionModel.simplify_px * self.grid / REFERENCE_GRID  # the same distance on the ground as 1 px of a 512 px map: at 1 px of a 256 px map the outlines lose 0.007 PQ
        self.surround = _int(self.card, "surround")  # v1.1-e: the network takes the tile with this many px of the map around it on every side, and predicts maps for all of it
        heavy = self.card.get("heavy_surround")
        self.heavy_surround = heavy if isinstance(heavy, int) and not isinstance(heavy, bool) else self.surround  # v1.1-g: the ViT and the conv encoder see the tile and this many px of it; the ResNet sees all of it
        self.resnet: ResNet | None = None
        self.channels = self.watershed.channels  # every map of the decoder is stored: the buildings can be found again from the files
        self.channel_names = self.watershed.channel_names
        self.vector_channels = self.watershed.vector

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        add_threshold_argument(parser)
        parser.add_argument(
            "--weights",
            required=True,
            help="the decoder: a file, or hub:<org>/<repo>/<path>[@revision], e.g. hub:LundAISociety/hot-models/v1/decoder.pt",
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
        self.encode: Callable[[Tensor], Tensor | list[Tensor]]
        if spec.pair is not None:
            vit_spec, convnext_spec = spec.pair
            vit, convnet = net.load_vit(self.device, vit_spec.taps, vit_spec.repo), net.load_convnext(self.device, convnext_spec.repo)
            finetuned = self.card.get("finetuned_encoder")
            if finetuned in (net.FINETUNED, net.FINETUNED_WITH_RESNET):  # the ConvNeXt was trained (with a ResNet): the decoder needs its weights
                trained = torch.load(encoder_file(self.weights), map_location=self.device)
                convnet.load_state_dict(net.part_of(trained, "convnext") if finetuned == net.FINETUNED_WITH_RESNET else trained)
                resnet_name = self.card.get("resnet")
                if finetuned == net.FINETUNED_WITH_RESNET and isinstance(resnet_name, str):
                    self.resnet = net.load_resnet(self.device, resnet_name, pretrained=False).requires_grad_(False)
                    self.resnet.load_state_dict(net.part_of(trained, "resnet"))
            # the maps of both, in the order the decoder fuses them
            convnext_px = _int(self.card, "convnext_px")  # v1.1-d: the ConvNeXt sees the image enlarged to this many px
            vit_input_px = _int(self.card, "vit_input_px")  # v1.1-d+: the ViT sees the image enlarged to this many px as well
            self.encode = lambda xs: net.encode_both(vit, convnet, xs, xs.shape[-1] // 16, vit_spec.taps, vit_spec.dim, convnext_px, vit_input_px)
        elif spec.convolutional:
            convnet = net.load_convnext(self.device, spec.repo)
            # the four stages, the deepest first
            self.encode = lambda xs: net.encode_stages(convnet, xs)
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

        from training.hot_worker import model as net

        F = torch.nn.functional
        size, surround = self.out_size, self.surround
        side = size + 2 * surround  # the tile and its surroundings
        assert tiles.shape[1] == SIZE + 2 * surround, f"the model takes tiles with {surround} px of the map around them: {tiles.shape[1]} px a side, not {SIZE + 2 * surround}"
        heavy_side = size + 2 * self.heavy_surround  # what the ViT and the conv encoder see
        outer = (side - heavy_side) // 2
        vit_px = self.vit_size * heavy_side // size
        with torch.no_grad(), torch.autocast(self.device.type, torch.bfloat16):
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            xn = (F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False) - self.mean) / self.std
            # as in training (Networks.logits): the encoders see the central part of the image at img_size resized to vit_size, the ResNet all of it
            seen = xn[..., outer : side - outer, outer : side - outer]
            xs = seen if vit_px == heavy_side else F.interpolate(seen, size=(vit_px,) * 2, mode="bilinear", align_corners=False)
            features = self.encode(xs)
            pads = net.pads_of(features, outer, heavy_side) if outer and isinstance(features, list) else []
            extras: list[Tensor] = self.resnet(xn) if self.resnet is not None else []
            p = torch.sigmoid(self.decoder(features, (side, side), xn, extras, pads).float())
        if size != self.grid:  # a model trained with --img-size 256: the watershed and the file expect self.grid (512) px maps
            p = F.interpolate(p, size=(side * self.grid // size,) * 2, mode="bilinear", align_corners=False)
        stored = self.watershed.stored(p.cpu().numpy(), side * SIZE // size)
        assert stored.shape[-1] == side * SIZE // size
        return Prediction({c: stored[:, i] for i, c in enumerate(self.channels)})

    def instances(self, maps: Maps) -> Instances:
        decoded = self.watershed.decoded(maps, maps.shape[-1] * self.grid // SIZE).astype(np.float32) / np.float32(255)
        return Instances(self.watershed.instances(decoded), decoded[0])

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
