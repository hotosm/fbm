"""The entry point: set up a run, train, sweep, and push the results."""

import sys
import traceback
from dataclasses import asdict

import torch

from .augment import Augment
from .checkpoint import push_to_hub, write_json
from .colour import load_cubes
from .config import Config, parse_args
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
        torch.zeros(1, device=device)  # fail now if cuda does not work on this machine, instead of finding out from a CPU-speed epoch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_everything(cfg.seed)  # before the decoder is created: its initial weights, and the augmentation draws on the GPU
    write_json(cfg.out / "config.json", asdict(cfg))
    write_json(cfg.out / "system.json", system_info(cfg, device))
    train_tiles, val_tiles = (
        load_windowed(cfg, cfg.train_split),
        load_split(cfg, cfg.val_split),
    )  # before the ViT: a wrong dataset fails at once
    train(cfg, log, Networks.load(cfg, device), train_tiles, val_tiles)


def train(cfg: Config, log: RunLog, nets: Networks, train_tiles: WindowedTiles, val_tiles: Tiles) -> None:
    """Train `nets` on the dataset of `cfg`, sweep the watershed with the best epoch, and push the results."""
    loss = Loss(cfg.lambda_interior, cfg.lambda_border, cfg.lambda_vector).to(nets.device)
    validator = Validator(cfg, nets, loss, log)
    trainer = Trainer(
        cfg, nets, loss, Augment(nets.device, cubes=load_cubes(cfg.luts) if cfg.luts else None), validator, train_tiles, val_tiles, log
    )
    parameters = sum(p.numel() for p in nets.decoder.parameters())
    log(f"training: {len(train_tiles)} train / {len(val_tiles)} val, params {parameters / 1e6:.2f}M")
    trainer.fit()
    try:
        trainer.sweep_best()
    except Exception:  # the trained weights are worth more than the sweep
        traceback.print_exc()
        log("sweep failed, continuing to the push")
    push_to_hub(cfg, log)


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
