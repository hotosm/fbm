"""Pixel metrics, and the panoptic quality of the predicted buildings.

The panoptic quality runs the watershed of `postprocess_vector` on a tile's predicted maps and matches the instances
to the label polygons (exact, not rasterised) at IoU > 0.5. It is recorded next to the pixel metrics and never used to
pick the best epoch. The watershed is CPU work, so it runs on a pool of processes that read the maps from shared memory.
"""

import multiprocessing
from collections.abc import Sequence
from multiprocessing.pool import AsyncResult
from types import TracebackType
from typing import Self

import cv2
import numpy as np
import rasterio.features
import shapely
import torch
from numpy.typing import NDArray
from postprocess_vector import Settings, instance_map
from shapely.strtree import STRtree
from torch import Tensor

from .preprocess import Label, TileXY, pixel_polygons

NAMES = (
    "interior",
    "border",
    "vector",
)  # what the metrics call the outputs; the two vector maps are one

type TileCounts = tuple[int, int, int, float]  # true positives, false positives, false negatives, the sum of the matched IoUs
type Maps = NDArray[np.float32] | NDArray[np.uint8]  # the maps of the tiles: probabilities, or 0..255
type Job = tuple[
    int, Sequence[Label], TileXY, Settings
]  # the index of the tile's maps, its labels, its coordinates, the watershed settings


class PixelMetrics:
    """IoU and F1 per output over a split, with a probability of 0.5 as the threshold.

    For the vector, the "IoU" counts a building pixel as right when its predicted vector is within 45 degrees of the target.
    """

    def __init__(self) -> None:
        self.intersection = torch.zeros(3)
        self.union = torch.zeros(3)
        self.predicted = torch.zeros(3)
        self.wanted = torch.zeros(3)

    def update(self, logits: Tensor, target: Tensor) -> None:
        predicted = (logits[:, :3] > 0).float()  # sigmoid > .5
        wanted = (target[:, :3] > 0.5).float()  # a soft target counts where it is > .5
        want_vector = target[:, 2:4] * 2 - 1
        got_vector = torch.sigmoid(logits[:, 2:4]) * 2 - 1
        inside = want_vector.square().sum(1) > 0.25
        cosine = (want_vector * got_vector).sum(1) / got_vector.square().sum(1).sqrt().clamp(min=1e-6)
        predicted[:, 2] = ((cosine > 0.7071) & inside).float()
        wanted[:, 2] = inside.float()
        self.intersection += (predicted * wanted).sum((0, 2, 3)).cpu()
        self.union += ((predicted + wanted) > 0).float().sum((0, 2, 3)).cpu()
        self.predicted += predicted.sum((0, 2, 3)).cpu()
        self.wanted += wanted.sum((0, 2, 3)).cpu()

    def result(self) -> dict[str, dict[str, float]]:
        iou = self.intersection / self.union.clamp(min=1)
        f1 = 2 * self.intersection / (self.predicted + self.wanted).clamp(min=1)
        return {name: {"iou": iou[i].item(), "f1": f1[i].item()} for i, name in enumerate(NAMES)}


def summary(counts: NDArray[np.float64], tiles: int) -> dict[str, float]:
    """PQ = SQ * RQ from the summed (tp, fp, fn, iou_sum) of the tiles."""
    tp, fp, fn, iou_sum = counts
    sq = iou_sum / max(tp, 1)
    rq = tp / max(tp + 0.5 * fp + 0.5 * fn, 1e-9)
    return {
        "pq": sq * rq,
        "sq": sq,
        "rq": rq,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tiles": tiles,
    }


def match_buildings(maps: NDArray[np.float32], labels: Sequence[Label], tile_xy: TileXY, settings: Settings) -> TileCounts:
    """Instances from the predicted maps (4, S, S) in [0, 1], matched one to one with the labelled buildings at IoU > 0.5."""
    instances = instance_map(maps[0], maps[1], maps[2:4], settings)
    parts: dict[int, list[shapely.Geometry]] = {}
    for geometry, value in rasterio.features.shapes(instances, mask=instances > 0):
        parts.setdefault(int(value), []).append(shapely.geometry.shape(geometry))
    predicted = [shapely.union_all(p) for p in parts.values()]
    wanted = pixel_polygons(labels, tile_xy, maps.shape[-1])
    tree = STRtree(wanted)
    used: set[int] = set()
    matched, iou_sum = 0, 0.0
    for building in predicted:
        for j in map(int, tree.query(building)):
            if j in used:
                continue
            overlap = building.intersection(wanted[j]).area
            iou = overlap / (building.area + wanted[j].area - overlap)
            if iou > 0.5:
                used.add(j)
                matched += 1
                iou_sum += iou
                break
    return matched, len(predicted) - matched, len(wanted) - matched, iou_sum


_maps: Maps | None = None  # the maps the workers of a pool read; set before the pool forks, so they share its memory


def shared_array[S: np.generic](dtype: type[S], shape: tuple[int, ...]) -> NDArray[S]:
    """A zeroed array in memory that forked processes share, so the maps are not pickled to them (3 MB per tile)."""
    raw = multiprocessing.RawArray(np.ctypeslib.as_ctypes_type(np.dtype(dtype).char), int(np.prod(shape)))
    return np.frombuffer(raw, dtype).reshape(shape)


def _score(job: Job) -> TileCounts:
    index, labels, tile_xy, settings = job
    assert _maps is not None
    maps = _maps[index]
    return match_buildings(
        maps if maps.dtype == np.float32 else maps.astype(np.float32) / 255,
        labels,
        tile_xy,
        settings,
    )


def _init_worker() -> None:
    cv2.setNumThreads(1)  # OpenCV's own thread pool does not survive a fork on macOS, and 24 workers with a pool each would only compete


class PanopticPool:
    """Processes that score tiles whose maps are in `maps` (tiles, 4, S, S), float32 probabilities or uint8 (0..255).

    Fork, not spawn: the workers must see the module global `_maps`, which exists in a forked process only. The pool is
    created after `maps` is set, and the maps may be written to while it runs.
    """

    def __init__(self, maps: Maps, procs: int) -> None:
        global _maps
        _maps = maps
        self._pool = multiprocessing.get_context("fork").Pool(procs, initializer=_init_worker)

    def submit(self, jobs: Sequence[Job]) -> AsyncResult[list[TileCounts]]:
        """Start scoring `jobs`; `.get()` on the result waits for their TileCounts."""
        return self._pool.map_async(_score, jobs, chunksize=4)

    def map(self, jobs: Sequence[Job]) -> list[TileCounts]:
        return self._pool.map(_score, jobs, chunksize=4)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        global _maps
        self._pool.terminate()
        _maps = None  # do not keep the last maps alive after the pool is gone
