"""The entry point: set up a run, train, sweep."""

import sys
import traceback
from dataclasses import asdict

import torch

from . import recipe
from .augment import Augment
from .checkpoint import write_json
from .config import ENCODER, Config, parse_args
from .data import Tiles, WindowedTiles, load_split, load_windowed
from .hardware import system_info
from .loss import Loss
from .model import Networks
from .runlog import RunLog
from .trainer import EXIT_SLOW_HOST, SlowHost, Trainer, seed_everything
from .validate import Validator


def run(cfg: Config, log: RunLog) -> None:
    device = cfg.torch_device
    if device.type == "cuda":
        try:
            torch.zeros(1, device=device)  # fail now if cuda does not work on this machine, instead of finding out from a CPU-speed epoch
        except RuntimeError as error:  # a broken host ("CUDA unknown error"): launch.py replaces it, as it does a slow one
            raise SlowHost(f"cuda does not work on this machine: {error}") from error
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_everything(cfg.seed)  # before the decoder is created: its initial weights, and the augmentation draws on the GPU
    write_json(cfg.out / "config.json", {**asdict(cfg), "encoder": ENCODER})  # the prediction code reads the encoder from it
    write_json(cfg.out / "system.json", system_info(cfg, device))
    train_tiles = load_windowed(cfg, recipe.TRAIN_SPLIT)  # before the encoder: a wrong dataset fails at once
    val_tiles, test_tiles = load_split(cfg, recipe.VAL_SPLIT), load_split(cfg, recipe.TEST_SPLIT)  # also before the encoder
    train(cfg, log, Networks.load(cfg, device), train_tiles, val_tiles, test_tiles)


def train(cfg: Config, log: RunLog, nets: Networks, train_tiles: WindowedTiles, val_tiles: Tiles, test_tiles: Tiles) -> None:
    """Train `nets` on the dataset of `cfg`, choosing the best epoch on `val_tiles`; sweep the watershed settings with it, score `test_tiles`
    with it once, and push the results."""
    loss = Loss(recipe.LAMBDA_INTERIOR, recipe.LAMBDA_BORDER, recipe.LAMBDA_VECTOR).to(nets.device)
    validator = Validator(cfg, nets, loss, log)
    trainer = Trainer(cfg, nets, loss, Augment(nets.device), validator, train_tiles, val_tiles, test_tiles, log)
    parameters = sum(p.numel() for p in nets.decoder.parameters())
    log(f"training: {len(train_tiles)} tiles, validating on {len(val_tiles)} tiles, testing on {len(test_tiles)}, params {parameters / 1e6:.2f}M")
    log_inputs(cfg, log, train_tiles)
    trainer.fit()
    try:
        trainer.tune_best()
    except Exception:  # the trained weights are worth more than the sweep
        traceback.print_exc()
        log("tune_best failed, continuing")
    try:
        trainer.test_best()
    except Exception:
        traceback.print_exc()
        log("test_best failed, continuing")


def log_inputs(cfg: Config, log: RunLog, train_tiles: WindowedTiles) -> None:
    """Say what the training data is made of, so that the log shows that the sharp images and the weights were found."""
    total = len(train_tiles)
    if train_tiles.context is None:
        log("sharp images: none (--context none)")
    else:
        sharp = sum(key in train_tiles.context.rows for key in train_tiles.keys)
        log(
            f"sharp images: {sharp} of {total} training tiles have one ({sharp / total:.1%}); a window takes them in {cfg.sharp_share:.0%} of the cases"
        )
    if train_tiles.ignore is None:
        log("ignore areas: none (--no-ignore, or the dataset has no ignore.parquet)")
    else:
        ignored = sum(key in train_tiles.ignore for key in train_tiles.keys)
        log(f"ignore areas: {ignored} of {total} training tiles have some ({ignored / total:.1%}), weighed down in the loss")
    weighted = {project: w[0] for project, w in train_tiles.weights.items()}
    tiles = sum(1 for project, _, _ in train_tiles.keys if project in weighted)
    log(
        f"project weights: {len(weighted)} projects count for less ({tiles} of {total} tiles); weights {sorted({round(w, 2) for w in weighted.values()})}"
    )


def main() -> None:
    cfg = parse_args()
    cfg.work.mkdir(parents=True, exist_ok=True)
    cfg.out.mkdir(parents=True, exist_ok=True)
    log = RunLog(cfg.out)
    try:
        run(cfg, log)
    except SlowHost as error:
        log(error)
        sys.exit(EXIT_SLOW_HOST)
    except BaseException:  # any failure, ^C included: keep whatever was trained before it
        traceback.print_exc()
        sys.exit(1)
