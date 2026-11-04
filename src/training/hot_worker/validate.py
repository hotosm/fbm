"""The validation pass, and the sweep over the watershed settings after training. Both run on training tiles only (a sample of the train
split, see cli.py): the validation and test splits are never loaded by the training, so nothing is tuned on them."""

import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from multiprocessing.pool import AsyncResult

import numpy as np
import torch
from numpy.typing import NDArray
from postprocess_vector import DEFAULT, SWEEP_VALUES, TUNABLE
from torch import Tensor

from .config import Config
from .data import Tiles, make_loader, upsample
from .hardware import memory_limit
from .loss import Loss
from .metrics import (
    NAMES,
    PanopticPool,
    PixelMetrics,
    TileCounts,
    shared_array,
    summary,
)
from .model import OUTPUTS, Networks, normalise
from .runlog import RunLog

type Batch = tuple[Tensor, Tensor]  # images (B, 256, 256, 3) uint8 and targets (B, 4, S, S) uint8
type Metrics = dict[str, dict[str, float]]  # what metrics.json holds: IoU and F1 per output, loss_parts, timing, panoptic
type Thresholds = dict[str, float]  # the watershed settings that the sweep moves
type Score = dict[str, float]  # the panoptic quality: pq, sq, rq, tp, fp, fn, tiles
type Trial = dict[str, float | Thresholds]  # a setting tried in a sweep (th) and its score

SWEEP_ROUNDS = 2
SWEEP_STEPS = (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)
MIN_GAIN = 1e-4  # panoptic quality that a change has to add to be kept


def moved(value: float, step: float) -> float:
    """A setting moved by `step`: a count by a share of itself, a probability by an amount, kept within [.01, .95]."""
    if isinstance(value, int):
        return max(1, round(value * (1 + 2 * step)))
    return round(min(max(value + step, 0.01), 0.95), 3)  # the sweeps of the v0.3 models all ended at the old floor of .05 for the border


def tune(
    score: Callable[[Thresholds], Score], start: Thresholds, log: RunLog, rounds: int = SWEEP_ROUNDS
) -> tuple[Thresholds, Score, list[Trial]]:
    """Coordinate descent: move one setting at a time and keep the move if the panoptic quality gains more than MIN_GAIN. A setting
    in SWEEP_VALUES tries each of its listed values, the others are `moved` by SWEEP_STEPS.
    It stops after `rounds` rounds over the settings, or sooner when a round changes nothing.

    Returns the best settings and their score, and every setting tried with its score.
    """
    current = dict(start)
    best = score(current)
    log(f"sweep: start PQ {best['pq']:.4f} at {current}")
    trail: list[Trial] = [{"th": dict(current), **best}]
    for _ in range(rounds):
        changed = False
        for name in start:  # in the order of the start, which is the order of TUNABLE
            values = SWEEP_VALUES.get(name) or [moved(current[name], step) for step in SWEEP_STEPS]
            for value in values:
                if value == current[name]:
                    continue
                result = score({**current, name: value})
                trail.append({"th": {**current, name: value}, **result})
                if result["pq"] > best["pq"] + MIN_GAIN:
                    best, current, changed = result, {**current, name: value}, True
                    log(f"sweep: {name}={value} -> PQ {result['pq']:.4f}")
        if not changed:
            break
    return current, best, trail


class Validator:
    def __init__(self, cfg: Config, nets: Networks, loss: Loss, log: RunLog) -> None:
        self.cfg = cfg
        self.nets = nets
        self.loss = loss
        self.log = log
        self._cache: dict[int, list[Batch]] = {}  # by the id of the split
        self._cached_bytes = 0
        self._maps: NDArray[np.float32] | None = None

    def batches(self, tiles: Tiles) -> Iterator[Batch]:
        """The batches of a split in order. A validation split is the same every epoch, so its decoded batches (about 1 MB
        each) are kept in RAM after the first pass, if they fit comfortably in the container."""
        if id(tiles) in self._cache:
            yield from self._cache[id(tiles)]
            return
        kept: list[Batch] = []
        size = 0
        for images, targets in make_loader(tiles, self.cfg, shuffle=False):
            kept.append((images, targets))
            size += images.numel() + targets.numel()
            yield images, targets
        if self._cached_bytes + size < memory_limit() * 0.25:
            self._cache[id(tiles)] = kept
            self._cached_bytes += size

    def logits(self, images: Tensor) -> Tensor:
        """Float32 logits of a batch. A short last batch is padded with copies of its first tile and cut again, so the
        compiled graphs see one shape and do not recompile."""
        count, batch = len(images), self.cfg.batch_size
        if count < batch:
            images = torch.cat([images, images[:1].expand(batch - count, *images.shape[1:])])
        x = normalise(upsample(images.to(self.nets.device), self.cfg.img_size))
        return self.nets.logits(x)[:count].float()

    @torch.no_grad()
    def run(self, tiles: Tiles) -> tuple[float, Metrics]:
        """The mean loss over the split, and its metrics: pixel IoU and F1, the loss parts, the timing and the panoptic quality."""
        started = time.time()
        self.nets.decoder.eval()
        pq_tiles = len(tiles)
        if self._maps is None or len(self._maps) != pq_tiles:
            self._maps = shared_array(np.float32, (pq_tiles, OUTPUTS, self.cfg.img_size, self.cfg.img_size))
        pixels = PixelMetrics()
        loss_sum, parts_sum, seen = 0.0, torch.zeros(3), 0
        pending: list[AsyncResult[list[TileCounts]]] = []
        # the panoptic quality of a batch runs on the CPUs while the GPU does the next batch
        with PanopticPool(self._maps, self.cfg.procs) as pool:
            for images, targets in self.batches(tiles):
                target = targets.to(self.nets.device).float() / 255
                logits = self.logits(images)
                scored = min(len(target), pq_tiles - seen)
                if scored > 0:  # the batches follow the split in order, so this one starts at tile `seen`
                    self._maps[seen : seen + scored] = torch.sigmoid(logits[:scored]).cpu().numpy()
                    jobs = [(seen + i, labels, xy, DEFAULT) for i, (labels, xy) in enumerate(tiles.labels_of(seen, scored))]
                    pending.append(pool.submit(jobs))
                parts = self.loss.parts(logits, target)
                loss_sum += self.loss.weighted(parts).item() * len(target)
                parts_sum += parts.cpu() * len(target)
                pixels.update(logits, target)
                seen += len(target)
            waiting = time.time()
            counts = np.sum([np.sum(result.get(), 0) for result in pending], 0) if pending else np.zeros(4)
            pq_wait = time.time() - waiting  # what is left of the panoptic quality after the last batch
        self.log(f"validation: {seen} tiles in {time.time() - started:.0f}s, of which {pq_wait:.0f}s waiting for the panoptic quality")
        metrics: Metrics = pixels.result()
        metrics["loss_parts"] = dict(zip(NAMES, [float(part) for part in parts_sum / seen], strict=True))  # before the weights
        metrics["timing"] = {"val_s": round(time.time() - started, 1), "pq_s": round(pq_wait, 1)}
        metrics["panoptic"] = summary(counts, pq_tiles)
        return loss_sum / seen, metrics

    @torch.no_grad()
    def sweep(self, tiles: Tiles) -> tuple[Thresholds, Score, list[Trial]]:
        """Tune the watershed settings on the tiles validated on (a sample of the training tiles), to see how much panoptic quality
        the defaults cost.

        The maps of the model are kept as uint8. The winner is optimistic: it is picked on the tiles it is scored on.
        """
        self.nets.decoder.eval()
        self._maps = None  # the float maps of the validation pass are 4 times the size of the uint8 ones below
        count = len(tiles)
        maps = shared_array(np.uint8, (count, OUTPUTS, self.cfg.img_size, self.cfg.img_size))
        done = 0
        for images, targets in self.batches(tiles):
            take = min(len(targets), count - done)
            if take <= 0:
                break
            maps[done : done + take] = np.rint(torch.sigmoid(self.logits(images)[:take]).cpu().numpy() * 255)
            done += take
        labelled = tiles.labels_of(0, count)
        with PanopticPool(maps, self.cfg.procs) as pool:

            def score(thresholds: Thresholds) -> Score:
                settings = replace(DEFAULT, **thresholds)
                jobs = [(i, labels, xy, settings) for i, (labels, xy) in enumerate(labelled)]
                return summary(np.sum(pool.map(jobs), 0), count)

            return tune(score, {name: getattr(DEFAULT, name) for name in TUNABLE}, self.log)

    @torch.no_grad()
    def maps_of(self, tiles: Tiles) -> NDArray[np.uint8]:
        """The model's maps of every tile as uint8 (tiles, 4, S, S) in shared memory. The batches are not kept: this is for a sample read once."""
        self.nets.decoder.eval()
        maps = shared_array(np.uint8, (len(tiles), OUTPUTS, self.cfg.img_size, self.cfg.img_size))
        done = 0
        for images, _ in make_loader(tiles, self.cfg, shuffle=False):
            maps[done : done + len(images)] = np.rint(torch.sigmoid(self.logits(images)).cpu().numpy() * 255)
            done += len(images)
        return maps
