"""The files a run writes to out/, and resuming from them.

dinov3_decoder_last.pt, epoch<N>.pt   the decoder's weights after each epoch (bare state dict, the format of the hub checkpoint)
dinov3_decoder_best.pt, metrics.json  the epoch with the lowest validation loss, and its metrics
loss_history.json                     the losses of every epoch
resume.pt                             weights, optimizer and epoch, to continue from; launch.py copies it to a replacement machine
config.json, system.json, perf.jsonl  the settings, the machine, and measurements for later analysis
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list[float])
    val_loss: list[float] = field(default_factory=list[float])
    val_pq: list[float] = field(default_factory=list[float])
    samples_per_s: list[float] = field(default_factory=list[float])
    lr: list[float] = field(default_factory=list[float])  # at the end of each epoch

    @classmethod
    def read(cls, path: Path) -> "History":
        return cls(**json.loads(path.read_text()))


def write_json(path: Path, data: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1, default=str))
    os.replace(temporary, path)  # a run that is killed while writing leaves the old file, not half of a new one


def save(obj: object, path: Path) -> None:
    """torch.save, whole or not at all."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def save_epoch(
    out: Path,
    epoch: int,
    decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    history: History,
    best: Mapping[str, object] | None,
    step: int,
) -> None:
    """Write the files of a finished epoch. `best` is the metrics.json of the epoch if it has the lowest validation loss so far;
    `step` the optimizer steps done, where the learning-rate schedule goes on from."""
    save(decoder.state_dict(), out / "dinov3_decoder_last.pt")
    save(decoder.state_dict(), out / f"epoch{epoch}.pt")  # every epoch is kept: the best loss is not the best panoptic quality
    if best is not None:
        save(decoder.state_dict(), out / "dinov3_decoder_best.pt")
        write_json(out / "metrics.json", best)
    write_json(out / "loss_history.json", history.__dict__)
    save(
        {"dec": decoder.state_dict(), "opt": optimizer.state_dict(), "epoch": epoch, "step": step}, out / "resume.pt"
    )  # the history is in loss_history.json


def load_resume(
    out: Path,
    decoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, History]:
    """Restore the weights and the optimizer from resume.pt; returns the epochs and the optimizer steps already done, and the
    history."""
    state = torch.load(out / "resume.pt", map_location=device)
    decoder.load_state_dict(state["dec"])
    optimizer.load_state_dict(state["opt"])
    return state["epoch"], state["step"], History.read(out / "loss_history.json")

