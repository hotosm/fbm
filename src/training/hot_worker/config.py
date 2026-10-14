"""The settings of one training run."""

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

PATCH = 16  # px of one token of the ViT


@dataclass(frozen=True)
class Config:
    dataset: str
    work: Path = Path("work")  # the dataset is downloaded here
    out: Path = Path("out")  # everything a run writes
    run_id: str = "run"
    out_repo: str | None = None  # hub repo (created private) that gets runs/<run_id>/ at the end
    revision: str | None = None  # dataset tag or commit
    train_split: str = "train"
    val_split: str = "validation"
    seed: int = 0  # the weights, the shuffling and the augmentation draws; the GPU kernels are still not deterministic
    epochs: int = 15
    batch_size: int = 32
    grad_accum: int = 1  # batches per optimizer step, for a machine that cannot fit the batch size at once
    lr: float = 5e-4
    img_size: int = 512  # the tiles are scaled up to this before the ViT
    limit: int = 0  # the first N tiles of each split, for a smoke test; 0 = all
    pq_tiles: int = 2000  # validation tiles that get a panoptic quality, which is CPU work; 0 = all
    border_radius: float = 2.0  # px; the border target falls from 1 on the outline to 0 this far away, on both sides
    interior_margin: float = 1.0  # px; the interior target stops this far inside the outline
    context: str | None = None  # dataset of sharper images of the tiles (`build-context`), a folder or a hub repo
    project_weights: Path | None = None  # json file of loss weights per project (`project-weights`)
    shift: float = 0.25  # tiles; how far the window of a training image may be moved against its tile, in x and in y
    min_side: float = 0.84  # tiles; the smallest window, a crop (0.84 is a crop of 70% of the area)
    max_side: float = 1.5  # tiles; the largest window, zooming out
    max_angle: float = 30.0  # degrees; how far the window may be turned either way (the flips and quarter turns come on top)
    sharp_share: float = 0.5  # share of the training images taken from the sharper images of the context, where it has them
    lambda_interior: float = 1.0
    lambda_border: float = 2.0
    lambda_vector: float = 4.0
    max_minutes: float = 0  # stop after the epoch that would cross this; 0 = no limit
    device: str = ""  # a torch device; empty: cuda when there is one, else cpu
    procs: int = field(default_factory=lambda: os.cpu_count() or 1)  # loader and panoptic-quality processes
    resume: bool = False  # continue from out/resume.pt
    min_sps: float = 0  # exit with code 3 if training is slower than this many samples/s: a slow machine to replace; 0 = no check

    def __post_init__(self) -> None:
        if self.img_size % PATCH:
            raise ValueError(f"img-size must be divisible by the patch size {PATCH}")
        if not 0 < self.min_side <= 1 <= self.max_side:
            raise ValueError("the window sides must satisfy 0 < min-side <= 1 <= max-side")
        if not 0 <= self.max_angle < 45 or self.shift < 0 or not 0 <= self.sharp_share <= 1:
            raise ValueError("max-angle must be in [0, 45), shift at least 0 and sharp-share in [0, 1]")

    @property
    def torch_device(self) -> "torch.device":
        import torch  # not at the top: train.py parses the flags with this module before it rents a pod, and needs no torch for that

        return torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    @property
    def grid(self) -> int:
        """Tokens per side of the ViT's output."""
        return self.img_size // PATCH


def parse_args(argv: Sequence[str] | None = None) -> Config:
    d = Config(dataset="")  # the defaults, in one place
    p = argparse.ArgumentParser(description="Train the building segmenter's decoder; started by train.py.")
    p.add_argument("dataset")
    p.add_argument("--work", type=Path, default=d.work)
    p.add_argument("--out", type=Path, default=d.out)
    p.add_argument("--run-id", default=d.run_id)
    p.add_argument(
        "--out-repo",
        default=d.out_repo,
        help="hub repo (created private) that gets runs/<run-id>/ at the end",
    )
    p.add_argument("--revision", default=d.revision, help="dataset tag or commit")
    p.add_argument("--train-split", default=d.train_split)
    p.add_argument("--val-split", default=d.val_split)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument(
        "--grad-accum",
        type=int,
        default=d.grad_accum,
        help="batches per optimizer step, for a machine that cannot fit --batch-size at once",
    )
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--img-size", type=int, default=d.img_size)
    p.add_argument(
        "--limit",
        type=int,
        default=d.limit,
        help="the first N tiles of each split (smoke test)",
    )
    p.add_argument(
        "--pq-tiles",
        type=int,
        default=d.pq_tiles,
        help="panoptic quality is computed on the first N validation tiles (0 = all)",
    )
    p.add_argument(
        "--border-radius",
        type=float,
        default=d.border_radius,
        help="px; the border target falls from 1 on the outline to 0 this far away, on both sides",
    )
    p.add_argument(
        "--interior-margin",
        type=float,
        default=d.interior_margin,
        help="px; the interior target stops this far inside the outline",
    )
    p.add_argument("--context", default=d.context, help="dataset of sharper images of the tiles (build-context): a folder or a hub repo")
    p.add_argument(
        "--project-weights", type=Path, default=d.project_weights, help="json file of loss weights per project (project-weights)"
    )
    p.add_argument(
        "--shift", type=float, default=d.shift, help="tiles; how far the window of a training image may be moved against its tile"
    )
    p.add_argument("--min-side", type=float, default=d.min_side, help="tiles; the smallest window (a crop)")
    p.add_argument("--max-side", type=float, default=d.max_side, help="tiles; the largest window (zooming out)")
    p.add_argument("--max-angle", type=float, default=d.max_angle, help="degrees; how far the window may be turned either way")
    p.add_argument(
        "--sharp-share", type=float, default=d.sharp_share, help="share of the training images taken from the context's sharper images"
    )
    p.add_argument("--lambda-interior", type=float, default=d.lambda_interior)
    p.add_argument("--lambda-border", type=float, default=d.lambda_border)
    p.add_argument("--lambda-vector", type=float, default=d.lambda_vector)
    p.add_argument(
        "--max-minutes",
        type=float,
        default=d.max_minutes,
        help="stop (and still save and push) after the epoch that would cross this; 0 = no limit",
    )
    p.add_argument("--device", default=d.device, help="a torch device (default: cuda when there is one, else cpu)")
    p.add_argument("--procs", type=int, default=d.procs)
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from out/resume.pt (train.py puts it there on a replacement machine)",
    )
    p.add_argument(
        "--min-sps",
        type=float,
        default=d.min_sps,
        help="exit with code 3 if training is slower than this many samples/s after the warm-up; 0 = no check",
    )
    return Config(**vars(p.parse_args(argv)))
