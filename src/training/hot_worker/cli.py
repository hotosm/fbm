"""The entry point: set up a run, train, sweep, and push the results."""

import sys
import traceback
from dataclasses import asdict

import numpy as np
import torch

from .augment import Augment
from .checkpoint import push_to_hub, write_json
from .colour import load_cubes
from .config import Config, parse_args
from .data import Tiles, WindowedTiles, load_windowed, training_sample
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
        except RuntimeError as error:  # a broken host ("CUDA unknown error"): train.py replaces it, as it does a slow one
            raise SlowHost(f"cuda does not work on this machine: {error}") from error
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_everything(cfg.seed)  # before the decoder is created: its initial weights, and the augmentation draws on the GPU
    write_json(cfg.out / "config.json", asdict(cfg))
    write_json(cfg.out / "system.json", system_info(cfg, device))
    train_tiles = load_windowed(cfg, cfg.train_split)  # before the ViT: a wrong dataset fails at once
    train(cfg, log, Networks.load(cfg, device), train_tiles, training_sample(train_tiles, cfg.val_tiles, cfg.seed))


def train(cfg: Config, log: RunLog, nets: Networks, train_tiles: WindowedTiles, val_tiles: Tiles) -> None:
    """Train `nets` on the dataset of `cfg`, sweep the watershed settings with the best epoch, and push the results."""
    loss = Loss(cfg.lambda_interior, cfg.lambda_border, cfg.lambda_vector).to(nets.device)
    validator = Validator(cfg, nets, loss, log)
    trainer = Trainer(
        cfg, nets, loss, Augment(nets.device, cubes=load_cubes(cfg.luts) if cfg.luts else None), validator, train_tiles, val_tiles, log
    )
    parameters = sum(p.numel() for p in nets.decoder.parameters())
    positions = np.searchsorted(train_tiles.indices, val_tiles.indices)  # where the validated tiles sit in the training split
    projects = len({train_tiles.keys[int(i)][0] for i in positions})
    log(
        f"training: {len(train_tiles)} tiles, {len(val_tiles)} of them validated on (from {projects} projects), params {parameters / 1e6:.2f}M"
    )
    log_inputs(cfg, log, train_tiles)
    trainer.fit()
    for sweep in (trainer.sweep_best, trainer.tune_best):
        try:
            sweep()
        except Exception:  # the trained weights are worth more than the sweeps
            traceback.print_exc()
            log(f"{sweep.__name__} failed, continuing")
    push_to_hub(cfg, log)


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
        log(f"ignore areas: {ignored} of {total} training tiles have some ({ignored / total:.1%}), left out of the loss")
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
        try:
            push_to_hub(cfg, log)
        except Exception as error:
            log(f"push after failure also failed: {error}")
        sys.exit(1)
