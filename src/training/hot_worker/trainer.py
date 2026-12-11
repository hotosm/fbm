"""The training loop: epochs of steps, a validation pass after each, and the sweep of the watershed settings at the end."""

import json
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader

from . import recipe
from .augment import Augment
from .checkpoint import History, load_best, load_resume, save_epoch, write_json
from .config import Config
from .data import Tiles, WindowedTiles, make_loader, upsample
from .hardware import gpu_stats, host_stats
from .loss import Loss
from .metrics import NAMES
from .model import Networks, normalise
from .runlog import RunLog
from .schedule import lr_at
from .tune import TUNE_TILES, Sample, draw_samples, score_weighted, sweep
from .validate import Metrics, Thresholds, Validator
from .watershed import VectorWatershed
from .weights import NEUTRAL

EXIT_SLOW_HOST = 3  # also in launch.py
STEPS_PER_WINDOW = 50  # steps between two log lines
SLOW_HOST_STEP = 150  # the step of the first epoch at which a machine that is too slow is given up on


class SlowHost(Exception):
    """This machine trains much slower than a healthy one with its GPU: launch.py should replace it."""


@dataclass
class EpochStats:
    loss: float  # mean over the epoch
    seconds: float
    steps: int
    seen: int  # samples
    loader_wait: float  # seconds spent waiting for the loader; if it is a large part of the epoch, the CPUs are the limit

    @property
    def samples_per_s(self) -> float:
        return self.seen / self.seconds


type Batch = tuple[
    Tensor, Tensor, Tensor, Tensor
]  # images (B, S, S, 3) uint8, targets (B, 3, S, S) uint8, valid (B, 2, S, S) float32, weights (B, 2)


@dataclass
class LogWindow:
    """The steps since the last log line."""

    start: float
    loader_wait: float = 0.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves the Generator's type unknown
    torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(
        self, cfg: Config, nets: Networks, loss: Loss, augment: Augment, validator: Validator, train: WindowedTiles, val: Tiles, test: Tiles, log: RunLog
    ) -> None:
        self.cfg = cfg
        self.nets = nets
        self.loss = loss
        self.augment = augment
        self.validator = validator
        self.train = train
        self.val = val
        self.test = test
        self.log = log
        self.device = nets.device
        groups = [(nets.decoder, 1.0), (nets.convnext, recipe.ENCODER_LR_SCALE), *([(nets.resnet, recipe.RESNET_LR_SCALE)] if nets.resnet else [])]  # each trained module with its share of the learning rate
        self.optimizer = torch.optim.AdamW(
            [{"params": list(module.parameters()), "lr": recipe.LEARNING_RATE * scale, "scale": scale} for module, scale in groups],
            weight_decay=recipe.WEIGHT_DECAY,
            fused=self.device.type == "cuda",
        )
        self._seed = cfg.seed
        self._loader = self._new_loader()
        self._total_steps = cfg.epochs * (len(self._loader) // recipe.GRAD_ACCUM)  # of the learning-rate schedule
        self._opt_step = 0  # optimizer steps done

    def fit(self) -> None:
        """Train for cfg.epochs, or from the epoch of out/resume.pt with cfg.resume, and stop early when the validation panoptic quality has not improved for
        `recipe.PATIENCE` epochs. Each epoch writes its files, see `checkpoint`."""
        first, history, best = self._resume() if self.cfg.resume else (0, History(), float("-inf"))
        epoch_seconds: list[float] = []
        for epoch in range(first, self.cfg.epochs):
            started = time.time()
            stats = self._train_epoch(epoch, first)
            val_loss, metrics = self._validate()
            epoch_seconds.append(time.time() - started)
            history.train_loss.append(stats.loss)
            history.val_loss.append(val_loss)
            history.val_pq.append(metrics["panoptic"]["pq"])
            history.samples_per_s.append(stats.samples_per_s)
            history.lr.append(self._lr())
            self._log_epoch(epoch, stats, val_loss, metrics)
            is_best = history.val_pq[-1] > best
            best = max(best, history.val_pq[-1])
            best_metrics = {"epoch": epoch + 1, "val_loss": val_loss, **metrics} if is_best else None
            save_epoch(self.cfg.out, epoch + 1, self.nets.decoder, self.nets.encoders, self.optimizer, history, best_metrics, self._opt_step)
            self.log(f"saved epoch {epoch + 1}")  # launch.py copies the results off the machine when it sees this
            if self.cfg.max_minutes and self.log.elapsed() / 60 + max(epoch_seconds) / 60 > self.cfg.max_minutes:
                self.log("time budget reached, stopping")
                break
            if len(history.val_pq) - 1 - int(np.argmax(history.val_pq)) >= recipe.PATIENCE:  # the first highest, as `is_best` takes it
                self.log(f"validation panoptic quality has not improved for {recipe.PATIENCE} epochs, stopping")
                break

    def tune_best(self) -> None:
        """Tune the watershed settings with the best epoch's weights on a sample of the training tiles, each counted by the weight of
        its project, and check them against the defaults on another sample. The result goes into metrics.json."""
        out = self.cfg.out
        load_best(out, self.nets.decoder, self.nets.encoders, self.device)
        tune_at, check_at = draw_samples(len(self.train), TUNE_TILES, self.cfg.seed)
        found = sweep(self._sample(tune_at), lambda: self._sample(check_at), self.cfg.procs, self.log, VectorWatershed().at_size(self.cfg.img_size))
        self.log.perf(kind="tune", s=round(found.seconds, 1), evals=len(found.trail), pq=round(found.tuned_pq, 4), checked_pq=round(found.checked_pq, 4))
        metrics = json.loads((out / "metrics.json").read_text())
        metrics["panoptic_tuned_weighted"] = found.record
        write_json(out / "metrics.json", metrics)
        write_json(out / "pq_sweep_weighted.json", found.trail)
        self.log(f"weighted sweep on {len(tune_at)} training tiles, checked on {len(check_at)} others")

    def test_best(self) -> None:
        """Score the test split with the best epoch's weights, at the default watershed settings and at the tuned ones (when `tune_best`
        found them), and put the result in metrics.json under `test`. Nothing is chosen with it: it is read once, after the epoch and the settings are."""
        out = self.cfg.out
        load_best(out, self.nets.decoder, self.nets.encoders, self.device)
        recorded = json.loads((out / "metrics.json").read_text())
        loss, metrics = self.validator.run(self.test)
        result: dict[str, object] = {"epoch": recorded["epoch"], "tiles": len(self.test), "loss": loss, **metrics}
        message = f"PQ {metrics['panoptic']['pq']:.4f} at the defaults"
        if "panoptic_tuned_weighted" in recorded:
            thresholds: Thresholds = recorded["panoptic_tuned_weighted"]["thresholds"]
            sample = Sample(self.validator.maps_of(self.test), self.test.labels_of(0, len(self.test)), np.ones(len(self.test)))
            tuned = score_weighted(sample, [thresholds], self.cfg.procs, VectorWatershed().at_size(self.cfg.img_size))[0]
            result["panoptic_tuned"] = {"thresholds": thresholds, **tuned}
            message += f", {tuned['pq']:.4f} at the tuned settings"
        recorded["test"] = result
        write_json(out / "metrics.json", recorded)
        self.log(f"test split, epoch {recorded['epoch']}: {len(self.test)} tiles, {message}, loss {loss:.4f}")

    def _sample(self, positions: NDArray[np.intp]) -> Sample:
        """The maps, the labels and the project weights of the training tiles at `positions`, as the tiles are stored (not windowed)."""
        tiles = Tiles(self.train.ds, self.train.indices[positions], self.cfg)
        weights = np.array([self.train.weights.get(self.train.keys[int(i)][0], NEUTRAL)[0] for i in positions])
        return Sample(self.validator.maps_of(tiles), tiles.labels_of(0, len(tiles)), weights)

    def _resume(self) -> tuple[int, History, float]:
        first, self._opt_step, history = load_resume(self.cfg.out, self.nets.decoder, self.nets.encoders, self.optimizer, self.device)
        torch.manual_seed(self.cfg.seed + first)  # pyright: ignore[reportUnknownMemberType]  # not the draws of an uninterrupted run, but fresh ones for the epochs still to run
        torch.cuda.manual_seed_all(self.cfg.seed + first)
        self._seed = self.cfg.seed + first
        self._loader = self._new_loader()
        self.log(f"resumed after epoch {first}, at optimizer step {self._opt_step} of {self._total_steps}")
        return first, history, max(history.val_pq)

    def _new_loader(self) -> DataLoader[Batch]:
        """The training loader, built once per run: its workers and its shuffling go on from epoch to epoch."""
        return make_loader(self.train, self.cfg, shuffle=True, seed=self._seed)

    def _timed_batches(self) -> Iterator[tuple[Batch, float]]:
        """The batches of one epoch with the seconds the training waited for each."""
        iterator = iter(self._loader)
        while True:
            waiting = time.time()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            yield batch, time.time() - waiting

    def _train_epoch(self, epoch: int, first_epoch: int) -> EpochStats:
        self.nets.decoder.train()
        self.optimizer.zero_grad(set_to_none=True)
        started = time.time()
        total = torch.zeros((), device=self.device)
        steps = seen = 0
        loader_wait = 0.0
        window = LogWindow(started)
        try:
            for batch, waited in self._timed_batches():
                loss, size = self._step(batch)
                steps += 1
                seen += size
                total += loss.detach()
                loader_wait += waited
                window.loader_wait += waited
                if steps % recipe.GRAD_ACCUM == 0:
                    for group in self.optimizer.param_groups:
                        group["lr"] = lr_at(self._opt_step, self._total_steps) * group["scale"]
                    self.optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch's Optimizer.step stub is partly unknown
                    self._opt_step += 1
                    self.optimizer.zero_grad(set_to_none=True)
                if steps % STEPS_PER_WINDOW == 0:
                    self._report_window(epoch, first_epoch, steps, seen, started, window, loss, size)
        except RuntimeError as error:  # a loader worker died (once, in a segfault, at the end of an epoch on a rented machine): end the epoch early, do not lose the run
            if "DataLoader worker" not in str(error) or steps == 0:
                raise
            self.log(f"loader worker crashed after {steps} steps ({str(error)[:120]}); ending epoch {epoch + 1} early with new workers")
            self._seed += 1  # another order than the one the crashed loader was on, not a replay of the first epoch's
            self._loader = self._new_loader()
            self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return EpochStats((total / max(steps, 1)).item(), time.time() - started, steps, seen, loader_wait)

    def _step(self, batch: Batch) -> tuple[Tensor, int]:
        """Forward and backward of one batch; returns the loss and the batch size."""
        images, targets, valid, weights = (t.to(self.device, non_blocking=True) for t in batch)
        x = self.augment(upsample(images, self.cfg.input_px))
        logits = self.nets.logits(normalise(x))
        loss = self.loss(logits.float(), targets.float() / 255, weights, valid)
        (loss / recipe.GRAD_ACCUM).backward()
        return loss, len(images)

    def _report_window(
        self, epoch: int, first_epoch: int, steps: int, seen: int, started: float, window: LogWindow, loss: Tensor, batch: int
    ) -> None:
        """Log the last STEPS_PER_WINDOW steps, and give up on a machine that is too slow."""
        value = loss.item()  # waits for the GPU, so the window includes all of its work
        now = time.time()
        seconds = now - window.start
        samples_per_s = STEPS_PER_WINDOW * batch / seconds
        self.log(f"  ep{epoch + 1} step {steps}  loss {value:.4f}  {seen / (now - started):.0f} samples/s")
        if epoch == first_epoch and steps == SLOW_HOST_STEP and samples_per_s < self.cfg.min_sps:
            raise SlowHost(
                f"only {samples_per_s:.0f} samples/s at step {SLOW_HOST_STEP} (expected at least {self.cfg.min_sps:.0f}): this machine is too slow"
            )
        self.log.perf(
            kind="train",
            epoch=epoch + 1,
            step=steps,
            loss=round(value, 4),
            lr=self.optimizer.param_groups[0]["lr"],
            samples_per_s=round(samples_per_s, 1),
            window_s=round(seconds, 2),
            data_wait_frac=round(window.loader_wait / seconds, 3),
            **gpu_stats(self.device),
            **host_stats(self.device),
        )
        window.start, window.loader_wait = now, 0.0

    def _lr(self) -> float:
        """The learning rate of the last optimizer step."""
        return float(self.optimizer.param_groups[0]["lr"])

    def _validate(self) -> tuple[float, Metrics]:
        try:
            return self.validator.run(self.val)
        except RuntimeError as error:
            if "DataLoader worker" not in str(error):
                raise
            self.log(f"loader worker crashed in validation ({str(error)[:120]}); trying once more")
            return self.validator.run(self.val)

    def _log_epoch(self, epoch: int, stats: EpochStats, val_loss: float, metrics: Metrics) -> None:
        pq = metrics["panoptic"]
        ious = "  ".join(f"{name} iou {metrics[name]['iou']:.3f}" for name in NAMES)
        self.log(
            f"epoch {epoch + 1}/{self.cfg.epochs}  lr {self._lr():.2e}  train {stats.loss:.4f}  val {val_loss:.4f}  {stats.samples_per_s:.0f} samples/s  {ious}"
            f"  PQ {pq['pq']:.3f} (SQ {pq['sq']:.3f} RQ {pq['rq']:.3f})"
        )
        self.log.perf(
            kind="epoch",
            epoch=epoch + 1,
            train_s=round(stats.seconds, 1),
            data_wait_s=round(stats.loader_wait, 1),
            steps=stats.steps,
            lr=self._lr(),
            train_samples_per_s=round(stats.samples_per_s, 1),
            val_loss=round(val_loss, 4),
            pq=round(pq["pq"], 4),
            **metrics["timing"],
            **host_stats(self.device),
        )
