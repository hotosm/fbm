"""The files a run writes to out/, resuming from them, and the push to the hub.

dinov3_decoder_last.pt, epoch<N>.pt   the decoder's weights after each epoch (bare state dict, the format of the hub checkpoint)
dinov3_decoder_best.pt, metrics.json  the epoch with the lowest validation loss, and its metrics
loss_history.json                     the losses of every epoch
resume.pt                             weights, optimizer and epoch, to continue from; train.py copies it to a replacement machine
config.json, system.json, perf.jsonl  the settings, the machine, and measurements for later analysis
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import Config
from .runlog import RunLog


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_pq: list[float] = field(default_factory=list)
    samples_per_s: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)  # at the end of each epoch; missing in runs from before the schedule

    @classmethod
    def read(cls, path: Path) -> "History":
        return cls(**json.loads(path.read_text()))


def write_json(path: Path, data: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1, default=str))
    os.replace(temporary, path)  # a run that is killed while writing leaves the old file, not half of a new one


def save(obj: Any, path: Path) -> None:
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
    best: dict[str, Any] | None,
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
) -> tuple[int, int | None, History]:
    """Restore the weights and the optimizer from resume.pt; returns the epochs and the optimizer steps already done (None in
    a resume.pt from before the schedule), and the history."""
    state = torch.load(out / "resume.pt", map_location=device)
    decoder.load_state_dict(state["dec"])
    optimizer.load_state_dict(state["opt"])
    return state["epoch"], state.get("step"), History.read(out / "loss_history.json")


def push_to_hub(cfg: Config, log: RunLog) -> None:
    """Upload out/ to runs/<run_id>/ of the hub repo, which is created private. Existing files of other runs are not touched."""
    if not cfg.out_repo:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(cfg.out_repo, private=True, exist_ok=True)  # private: the run may be on a private dataset
    api.upload_folder(
        repo_id=cfg.out_repo,
        folder_path=str(cfg.out),
        path_in_repo=f"runs/{cfg.run_id}",
        ignore_patterns=["*.log"],
        commit_message=f"run {cfg.run_id}",
    )
    log(f"pushed to https://huggingface.co/{cfg.out_repo}/tree/main/runs/{cfg.run_id}")
