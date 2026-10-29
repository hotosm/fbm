"""The settings of one training run.

Each field of `Config` is a flag of the command line (`shift` is `--shift`, `max_angle` is `--max-angle`), with its default and
its help text written once, here. The defaults are the recipe of the best ViT-S model, v0.4.1-lr-wide: all splits, the sharp
images of the highres context, the ignore areas, a cosine learning rate peaking at 1e-3, and the wide decoder (`model.Decoder`, trunk 128).
A flag whose value may be none takes `none` (`--context none`); a yes/no flag has a `--no-` form (`--no-ignore`).
"""

# ruff: noqa: RUF009  (`option` is a dataclass field with a help text, not a default that is shared)
import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, get_args, get_type_hints

if TYPE_CHECKING:
    import torch

PATCH = 16  # px of one token of the ViT
VIT = "facebook/dinov3-vits16-pretrain-lvd1689m"  # gated: the HF token must have accepted the licence
TAPS = (2, 5, 8, 11)  # the blocks of the ViT whose output goes to the decoder
DIM = 384  # channels of the ViT
ENCODERS: dict[str, tuple[str, tuple[int, ...], int | tuple[int, ...]]] = {  # --encoder: the backbone on the hub, the blocks (ConvNeXt: stages) that are tapped by default, and the channels of each tap
    "vits16": (VIT, TAPS, DIM),
    "vitl16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", (5, 11, 17, 23), 1024),
    "vits16plus": ("facebook/dinov3-vits16plus-pretrain-lvd1689m", TAPS, DIM),  # 29M, gated SiLU MLP
    # distilled ConvNeXts: stages at strides 8, 16, 32 (96/192/384/768 channels per stage), brought to the stride-16 grid
    "convnext-tiny": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", (1, 2, 3), (96, 192, 384, 768)),
    "convnext-small": ("facebook/dinov3-convnext-small-pretrain-lvd1689m", (1, 2, 3), (96, 192, 384, 768)),
}


def option[T](default: T, help: str) -> T:
    """A field with a default, and the help of its flag."""
    return field(default=default, metadata={"help": help})


@dataclass(frozen=True)
class Config:
    dataset: str = field(metadata={"help": "a folder or a hub repo in the pipeline.layout format"})
    work: Path = option(Path("work"), "where the dataset is downloaded")
    out: Path = option(Path("out"), "where everything the run writes goes")
    run_id: str = option("run", "the name of the run on the hub")
    out_repo: str | None = option(None, "hub repo (created private) that gets runs/<run-id>/ at the end")
    revision: str | None = option(None, "dataset tag or commit")
    train_split: str = option("train+validation+test", "the splits to train on, joined with + (all of them: nothing is held out)")
    val_tiles: int = option(
        2000,
        "training tiles whose loss and panoptic quality are logged after each epoch: a fixed sample, drawn in proportion to the"
        " weights of their projects (every tile is trained on, so this measures fit, not generalisation)",
    )
    seed: int = option(0, "the weights, the shuffling and the augmentation draws; the GPU kernels are still not deterministic")
    epochs: int = option(15, "epochs")
    batch_size: int = option(32, "samples per step")
    grad_accum: int = option(1, "batches per optimizer step, for a machine that cannot fit --batch-size at once")
    lr: float = option(1e-3, "the learning rate of AdamW; with --schedule cosine, the peak")
    schedule: str = option(
        "cosine", "the learning rate over the run: constant, or cosine (a linear warmup to --lr, then a cosine decay to --min-lr at the last step)"
    )
    warmup_steps: int = option(500, "optimizer steps of the warmup of --schedule cosine, from 1% of --lr up to it")
    min_lr: float = option(1e-5, "the learning rate at the last step of --schedule cosine")
    weight_decay: float = option(1e-4, "the weight decay of AdamW (decoupled: each step shrinks the weights by lr x this)")
    decoder_hidden: int = option(128, "channels of the decoder's trunk, where the ViT's layers are fused: a multiple of 32 (128 in the published models)")
    decoder_fine: int = option(2, "multiplier of the channels at 1/4, 1/2 and full size: 1, 2 (the wide decoder of v0.4-lr-wide) or 4")
    encoder: str = option(
        "vits16", "the frozen DINOv3: vits16 (21M parameters, the published models), vitl16 (300M), vits16plus (29M), convnext-tiny (28M), convnext-small (50M)"
    )
    img_size: int = option(512, "px; the size of the decoder's output and the targets (and of what the ViT sees, unless --vit-size)")
    vit_size: int = option(0, "px the ViT sees (a multiple of 16), the image resized from --img-size; 0 = --img-size. 384 = 0.56x the tokens of 512")
    taps: str = option(
        "", "the blocks (ConvNeXt: stages) whose output goes to the decoder, joined with a comma, e.g. 2,5,8; the blocks after the last are"
        " not run (a truncated ViT); empty = the encoder's default"
    )
    token_pool: int = option(-1, "ViT block after which the patch tokens are 2x2 average-pooled (4x fewer for the later blocks); -1 = none")
    decoder_trunk: int = option(2, "ConvBlocks in the decoder's trunk after the fusion")
    decoder_fusion: str = option("blocks", "how the taps are fused: blocks (a ConvBlock after each tap), or sum (the projections summed, one ConvBlock)")
    decoder_conv: str = option("full", "the decoder's 3x3 convs: full, or dw (depthwise-separable: a depthwise 3x3 and a 1x1)")
    decoder_norm: str = option("gn", "the decoder's norm: gn (GroupNorm), or bn (BatchNorm, folded into the convs for inference)")
    decoder_act: str = option("gelu", "the decoder's activation: gelu or relu")
    decoder_convs: int = option(2, "3x3 convs per ConvBlock: 2, or 1")
    decoder_out: str = option("full", "full: the last stage (final_up) at --img-size; half: no final_up, the logits at half size upsampled bilinearly")
    limit: int = option(0, "the first N tiles of each split, for a smoke test; 0 = all")
    border_radius: float = option(2.0, "px; the border target falls from 1 on the outline to 0 this far away, on both sides")
    interior_margin: float = option(1.0, "px; the interior target stops this far inside the outline")
    context: str | None = option(
        "LundAISociety/hot-building-segmentation-highres",
        "dataset of sharper images of the tiles (build-context): a folder or a hub repo; several, joined with a comma; none for no context",
    )
    project_weights: Path | None = option(None, "json file of loss weights per project (project_weights.json)")
    ignore: bool = option(
        True,
        "count the areas of the dataset's ignore.parquet (buildings the labels likely miss, pipeline step `missing`) for half in the loss;"
        " a dataset without the file has none",
    )
    shift: float = option(0.25, "tiles; how far the window of a training image may be moved against its tile, in x and in y")
    min_side: float = option(0.84, "tiles; the smallest window, a crop (0.84 is a crop of 70% of the area)")
    max_side: float = option(1.5, "tiles; the largest window, zooming out")
    max_angle: float = option(180.0, "degrees; how far the window may be turned either way (180: all the way round)")
    mirror: float = option(0.5, "share of the windows that are mirrored, left to right")
    sharp_share: float = option(0.5, "share of the training images taken from the sharper images of the context, where it has them")
    luts: Path | None = option(None, "folder of .cube colour-grading files, used besides the built-in looks")
    lambda_interior: float = option(1.0, "the weight of the interior loss")
    lambda_border: float = option(2.0, "the weight of the border loss")
    lambda_vector: float = option(4.0, "the weight of the vector loss")
    max_minutes: float = option(0, "stop (and still save and push) after the epoch that would cross this; 0 = no limit")
    device: str = option("", "a torch device (default: cuda when there is one, else cpu)")
    procs: int = option(os.cpu_count() or 1, "loader and panoptic-quality processes")
    resume: bool = option(False, "continue from out/resume.pt (train.py puts it there on a replacement machine)")
    min_sps: float = option(
        0, "exit with code 3 if training is slower than this many samples/s after the warm-up: a slow machine to replace; 0 = no check"
    )

    def __post_init__(self) -> None:
        if self.img_size % PATCH:
            raise ValueError(f"img-size must be divisible by the patch size {PATCH}")
        if not 0 < self.min_side <= 1 <= self.max_side:
            raise ValueError("the window sides must satisfy 0 < min-side <= 1 <= max-side")
        if not 0 <= self.max_angle <= 180 or self.shift < 0 or not 0 <= self.sharp_share <= 1 or not 0 <= self.mirror <= 1:
            raise ValueError("max-angle must be in [0, 180], shift at least 0, and sharp-share and mirror in [0, 1]")
        if self.schedule not in ("constant", "cosine") or self.warmup_steps < 0 or not 0 <= self.min_lr <= self.lr:
            raise ValueError("schedule must be constant or cosine, warmup-steps at least 0, and min-lr in [0, lr]")
        if self.decoder_hidden < 32 or self.decoder_hidden % 32 or self.decoder_fine not in (1, 2, 4) or self.weight_decay < 0:  # GroupNorm's 32 groups
            raise ValueError("decoder-hidden must be a multiple of 32, decoder-fine 1, 2 or 4, and weight-decay at least 0")
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {', '.join(ENCODERS)}")
        if self.vit_size % PATCH or (self.vit_size and self.vit_size > self.img_size):
            raise ValueError(f"vit-size must be 0 or a multiple of {PATCH} up to img-size")
        if self.decoder_fusion not in ("blocks", "sum") or self.decoder_conv not in ("full", "dw") or self.decoder_norm not in ("gn", "bn"):
            raise ValueError("decoder-fusion must be blocks or sum, decoder-conv full or dw, decoder-norm gn or bn")
        if self.decoder_act not in ("gelu", "relu") or self.decoder_out not in ("full", "half") or self.decoder_convs not in (1, 2) or self.decoder_trunk < 0:
            raise ValueError("decoder-act must be gelu or relu, decoder-out full or half, decoder-convs 1 or 2, decoder-trunk at least 0")
        if self.token_pool >= 0 and (self.encoder.startswith("convnext") or self.token_pool >= max(self.tap_blocks) or (self.vit_px // PATCH) % 2):
            raise ValueError("token-pool needs a ViT, a block before the last tap, and an even grid")

    @property
    def torch_device(self) -> "torch.device":
        import torch  # not at the top: train.py parses the flags with this module before it rents a pod, and needs no torch for that

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @property
    def vit_px(self) -> int:
        """px the backbone sees."""
        return self.vit_size or self.img_size

    @property
    def tap_blocks(self) -> tuple[int, ...]:
        return tuple(int(t) for t in self.taps.split(",")) if self.taps else ENCODERS[self.encoder][1]

    @property
    def grid(self) -> int:
        """Tokens per side of the ViT's output (ConvNeXt: of its stride-16 stage)."""
        return self.vit_px // PATCH

    def decoder_kwargs(self) -> "DecoderKw":
        """The Decoder's architecture, as written to config.json (the prediction code reads it back from there)."""
        return decoder_kwargs(
            {
                "decoder_trunk": self.decoder_trunk,
                "decoder_fusion": self.decoder_fusion,
                "decoder_conv": self.decoder_conv,
                "decoder_norm": self.decoder_norm,
                "decoder_act": self.decoder_act,
                "decoder_convs": self.decoder_convs,
                "decoder_out": self.decoder_out,
            }
        )


class DecoderConfig(TypedDict, total=False):
    """The keys of a run's config.json that set the Decoder's architecture (an older run has fewer of them)."""

    decoder_trunk: int
    decoder_fusion: str
    decoder_conv: str
    decoder_norm: str
    decoder_act: str
    decoder_convs: int
    decoder_out: str


class DecoderKw(TypedDict):
    """The knobs of `Decoder` that a run's config.json sets."""

    trunk: int
    fusion: str
    conv: str
    norm: str
    act: str
    convs: int
    out_scale: str


def decoder_kwargs(cfg: DecoderConfig) -> DecoderKw:
    """The Decoder's knobs from a config.json; a key a published (older) config does not have takes the default of before."""
    return {
        "trunk": cfg.get("decoder_trunk", 2),
        "fusion": cfg.get("decoder_fusion", "blocks"),
        "conv": cfg.get("decoder_conv", "full"),
        "norm": cfg.get("decoder_norm", "gn"),
        "act": cfg.get("decoder_act", "gelu"),
        "convs": cfg.get("decoder_convs", 2),
        "out_scale": cfg.get("decoder_out", "full"),
    }


def _or_none(kind: Callable[[str], object]) -> Callable[[str], object]:
    """`kind`, or None for the value `none`."""
    return lambda value: None if value.lower() == "none" else kind(value)


def parse_args(argv: Sequence[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="Train the building segmenter's decoder; started by train.py.")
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
