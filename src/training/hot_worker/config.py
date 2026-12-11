"""The settings of one training run.

Each field of `Config` is a flag of the command line (`shift` is `--shift`, `max_angle` is `--max-angle`), with its default and
its help text written once, here. The defaults are the recipe of the best ViT-S model, v0.4.1-lr-wide (all splits, the sharp
images of the highres context), but with the ViT-L/16 and the ConvNeXt-T encoders together on the native 256 px tile. The rest of the
recipe, the numbers that are not flags (the learning rate and its schedule, the decoder's width, the loss weights, ...), is in
`recipe.py`.
A flag whose value may be none takes `none` (`--context none`); a yes/no flag has a `--no-` form (`--no-resume`).
"""

# ruff: noqa: RUF009  (`option` is a dataclass field with a help text, not a default that is shared)
import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, get_args, get_type_hints

from . import recipe

if TYPE_CHECKING:
    import torch

PATCH = 16  # px of one token of the ViT
STRIDE = 32  # px of one cell of the ConvNeXt's deepest stage: what both encoders see is a multiple of it (and so of PATCH)
VIT_ENCODER = "facebook/dinov3-vitl16-pretrain-lvd1689m"
ENCODER_TAPS = (5, 11, 17, 23)  # the blocks of the ViT-L whose output goes to the decoder
ENCODER_DIM = 1024  # channels of the ViT-L
CONVNEXT_ENCODER = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
HRNET_ENCODER = "timm/hrnet_w48_ssld.paddle_in1k"
# channels of the four maps of each conv encoder at 1/32, 1/16, 1/8 and 1/4 of the image, the deepest first (the ConvNeXt-T's stages; the HRNet's branches: its width, 2x, 4x, 8x)
CONV_DIMS = {CONVNEXT_ENCODER: (768, 384, 192, 96), HRNET_ENCODER: (384, 192, 96, 48)}
RESNET_DIMS = (512, 256, 128, 64)  # channels of the four maps of a ResNet-18 at 1/32, 1/16, 1/8 and 1/4 of the image, the deepest first
CONV_ENCODER = recipe.CONV_ENCODER
STAGE_DIMS = CONV_DIMS[CONV_ENCODER]
ENCODERS = (VIT_ENCODER, CONV_ENCODER)  # the encoders of a run (the ViT frozen); the DINOv3 ones are gated: the HF token must have accepted the licence of each
ENCODER = "+".join(ENCODERS)  # their name in config.json, where the prediction code reads it (predictions.encoders)
# the ViT-S/16 of the models before v1.0, which the web export still loads
VIT = "facebook/dinov3-vits16-pretrain-lvd1689m"
TAPS = (2, 5, 8, 11)
DIM = 384


def option[T](default: T, help: str) -> T:
    """A field with a default, and the help of its flag."""
    return field(default=default, metadata={"help": help})


@dataclass(frozen=True)
class Config:
    dataset: str = field(metadata={"help": "a folder or a hub repo in the pipeline.layout format"})
    work: Path = option(Path("work"), "where the dataset is downloaded")
    out: Path = option(Path("out"), "where everything the run writes goes")
    run_id: str = option("run", "the id of the run")
    revision: str | None = option(None, "dataset tag or commit")
    seed: int = option(0, "the weights, the shuffling and the augmentation draws; the GPU kernels are still not deterministic")
    epochs: int = option(15, "epochs")
    batch_size: int = option(32, "samples per step")
    img_size: int = option(
        256, "px; the size of the image, the decoder's output and the targets (and of what the encoders see, unless --vit-size). 256 is the native tile"
    )
    vit_size: int = option(0, "px the encoders see (a multiple of 32), the image resized from --img-size; 0 = --img-size")
    context: str | None = option(
        "LundAISociety/hot-building-segmentation-highres",
        "dataset of sharper images of the tiles (build-context): a folder or a hub repo; several, joined with a comma; none for no context",
    )
    shift: float = option(0.25, "tiles; how far the window of a training image may be moved against its tile, in x and in y")
    min_side: float = option(0.84, "tiles; the smallest window, a crop (0.84 is a crop of 70% of the area)")
    max_side: float = option(1.5, "tiles; the largest window, zooming out")
    max_angle: float = option(180.0, "degrees; how far the window may be turned either way (180: all the way round)")
    mirror: float = option(0.5, "share of the windows that are mirrored, left to right")
    sharp_share: float = option(0.5, "share of the training images taken from the sharper images of the context, where it has them")
    max_minutes: float = option(0, "stop (and still save and push) after the epoch that would cross this; 0 = no limit")
    device: str = option("", "a torch device (default: cuda when there is one, else cpu)")
    procs: int = option(os.cpu_count() or 1, "loader and panoptic-quality processes")
    resume: bool = option(False, "continue from out/resume.pt (launch.py puts it there on a replacement machine)")
    min_sps: float = option(
        0, "exit with code 3 if training is slower than this many samples/s after the warm-up: a slow machine to replace; 0 = no check"
    )

    def __post_init__(self) -> None:
        if self.img_size % STRIDE:
            raise ValueError(f"img-size must be divisible by the stride {STRIDE} of the ConvNeXt")
        if not 0 < self.min_side <= 1 <= self.max_side:
            raise ValueError("the window sides must satisfy 0 < min-side <= 1 <= max-side")
        if not 0 <= self.max_angle <= 180 or self.shift < 0 or not 0 <= self.sharp_share <= 1 or not 0 <= self.mirror <= 1:
            raise ValueError("max-angle must be in [0, 180], shift at least 0, and sharp-share and mirror in [0, 1]")
        if self.vit_size % STRIDE or (self.vit_size and self.vit_size > self.img_size):
            raise ValueError(f"vit-size must be 0 or a multiple of {STRIDE} up to img-size")

    @property
    def torch_device(self) -> "torch.device":
        import torch  # not at the top: launch.py parses the flags with this module before it rents a pod, and needs no torch for that

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @property
    def heavy_px(self) -> int:
        """px a side of what the ViT and the conv encoder see: the tile and `recipe.HEAVY_SURROUND` px around it (the ResNet sees all of `input_px`)."""
        return self.img_size + 2 * recipe.HEAVY_SURROUND

    @property
    def vit_px(self) -> int:
        """px the encoders see: the image of `heavy_px` px, resized as `vit_size` is to `img_size`."""
        return (self.vit_size or self.img_size) * self.heavy_px // self.img_size

    @property
    def grid(self) -> int:
        """Tokens per side of the ViT's output."""
        return self.vit_px // PATCH

    @property
    def input_px(self) -> int:
        """px a side of the images the networks take: the tile and the map around it (`recipe.SURROUND` px on every side), which the networks predict maps for."""
        return self.img_size + 2 * recipe.SURROUND


def _or_none(kind: Callable[[str], object]) -> Callable[[str], object]:
    """`kind`, or None for the value `none`."""
    return lambda value: None if value.lower() == "none" else kind(value)


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Train the building segmenter's decoder; started by launch.py.")
    hints = get_type_hints(Config)  # the annotations as types (`f.type` is a string where the annotations are lazy)
    for f in fields(Config):
        text = f.metadata["help"].replace("%", "%%")  # argparse reads a % in a help text as a format
        if f.default is MISSING:  # the dataset, which is not a flag
            parser.add_argument(f.name, help=text)
            continue
        flag = "--" + f.name.replace("_", "-")
        hint = hints[f.name]
        if hint is bool:
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=f.default, help=text)
        else:
            kind: Callable[[str], object] = next(t for t in (*get_args(hint), hint) if t is not type(None))  # `Path | None` is read as a Path
            if kind not in (str, int, float, Path):
                raise TypeError(f"Config.{f.name}: --{f.name.replace('_', '-')} has the type {hint}, which argparse cannot read from a string")
            if type(None) in get_args(hint):
                kind = _or_none(kind)
            parser.add_argument(flag, dest=f.name, type=kind, default=f.default, help=text)
    return Config(**vars(parser.parse_args(argv)))


def from_saved(saved: Mapping[str, object]) -> Config:
    """The Config of a finished run, from the config.json it wrote (the fields it has; the others at their defaults)."""
    argv = [str(saved["dataset"])]
    for f in fields(Config):
        if f.name == "dataset" or f.name not in saved:
            continue
        flag, value = "--" + f.name.replace("_", "-"), saved[f.name]
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + flag[2:])
        else:
            argv += [flag, "none" if value is None else str(value)]
    return parse_args(argv)
