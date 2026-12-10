"""The files a run writes to out/, and resuming from them.

dinov3_decoder_last.pt                the decoder's weights after the last epoch (bare state dict, the format of the hub checkpoint)
dinov3_decoder_best.pt, metrics.json  the epoch with the highest validation panoptic quality, and its metrics
dinov3_encoder_best.pt                the ConvNeXt's weights of that epoch (bare state dict, fp32): the decoder is only right with them
loss_history.json                     the losses and panoptic qualities of every epoch
resume.pt                             both weights, optimizer and epoch, to continue from; launch.py copies it to a replacement machine
config.json, system.json, perf.jsonl  the settings, the machine, and measurements for later analysis
"""

import json
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # its signature is partly untyped


class Weighted(Protocol):
    """A decoder or an encoder: something with weights to save and load."""

    def state_dict(self) -> dict[str, torch.Tensor]: ...
    def load_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> object: ...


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
    decoder: Weighted,
    encoder: Weighted,
    optimizer: torch.optim.Optimizer,
    history: History,
    best: Mapping[str, object] | None,
    step: int,
) -> None:
    """Write the files of a finished epoch. `best` is the metrics.json of the epoch if it has the highest validation panoptic quality so far;
    `step` the optimizer steps done, where the learning-rate schedule goes on from. There is no file for each epoch: the encoder changes, so
    a decoder of an epoch is no use without its encoder, and the two together are 130 MB."""
    save(decoder.state_dict(), out / "dinov3_decoder_last.pt")
    if best is not None:
        save(decoder.state_dict(), out / "dinov3_decoder_best.pt")
        save(encoder.state_dict(), out / "dinov3_encoder_best.pt")
        write_json(out / "metrics.json", best)
    write_json(out / "loss_history.json", history.__dict__)
    save(
        {"dec": decoder.state_dict(), "enc": encoder.state_dict(), "opt": optimizer.state_dict(), "epoch": epoch, "step": step}, out / "resume.pt"
    )  # the history is in loss_history.json


def load_resume(
    out: Path,
    decoder: Weighted,
    encoder: Weighted,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, History]:
    """Restore the weights and the optimizer from resume.pt; returns the epochs and the optimizer steps already done, and the
    history."""
    state = torch.load(out / "resume.pt", map_location=device)
    decoder.load_state_dict(state["dec"])
    encoder.load_state_dict(state["enc"])
    optimizer.load_state_dict(state["opt"])
    return state["epoch"], state["step"], History.read(out / "loss_history.json")


def load_best(out: Path, decoder: Weighted, encoder: Weighted, device: torch.device) -> None:
    """The weights of the best epoch (`dinov3_decoder_best.pt` and `dinov3_encoder_best.pt`) into the decoder and the encoder."""
    decoder.load_state_dict(torch.load(out / "dinov3_decoder_best.pt", map_location=device))
    encoder.load_state_dict(torch.load(out / "dinov3_encoder_best.pt", map_location=device))


def load_published_decoder(decoder: Weighted, spec: str, device: torch.device, fresh: Collection[int] = ()) -> None:
    """The weights of a decoder on the hub into `decoder`: `spec` is `<org>/<repo>/<path in the repo>`, the decoder.pt of a model of hot-models. The projection and the input
    statistics of the maps at the positions `fresh` stay as they are: they are the conv encoder's, and this decoder was trained with another one (the other weights fit as they are, or this raises)."""
    org, repo, *path = spec.split("/")
    published: dict[str, torch.Tensor] = torch.load(hf_hub_download(f"{org}/{repo}", "/".join(path)), map_location=device)
    skipped = tuple(f"{part}.{i}." for part in ("projections", "input_norms") for i in fresh)
    state = decoder.state_dict()
    state.update({key: value for key, value in published.items() if not key.startswith(skipped)})
    decoder.load_state_dict(state)

