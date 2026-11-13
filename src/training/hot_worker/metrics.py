"""Pixel metrics, and the panoptic quality of the predicted buildings.

The panoptic quality runs the watershed of `postprocess_vector` on a tile's predicted maps and matches the instances
to the label polygons (exact, not rasterised) at IoU > 0.5. It is recorded next to the pixel metrics, and picks the best epoch
(at the watershed settings of `recipe.VALIDATION_SETTINGS`). The watershed is CPU work, so it runs on a pool of processes that read the maps from shared memory.
"""

import multiprocessing
from collections.abc import Sequence
from dataclasses import replace
from multiprocessing.pool import AsyncResult
from types import TracebackType
from typing import NamedTuple, Self

import cv2
import numpy as np
import rasterio.features
import shapely
import torch
from numpy.typing import NDArray
from postprocess_vector import instance_map, piece_features
from shapely.strtree import STRtree
from torch import Tensor

from .preprocess import Label, TileXY, pixel_polygons
from .watershed import Flowing, Watershed

NAMES = (
    "interior",
    "vector",
)  # what the metrics call the outputs; the two vector maps are one

type TileCounts = tuple[int, int, int, float]  # true positives, false positives, false negatives, the sum of the matched IoUs
type Maps = NDArray[np.float32] | NDArray[np.uint8]  # the maps of the tiles: probabilities, or 0..255
type Job = tuple[
    int, Sequence[Label], TileXY, Watershed
]  # the index of the tile's maps, its labels, its coordinates, the watershed with the settings to score


class PixelMetrics:
    """IoU and F1 per output over a split, with a probability of 0.5 as the threshold.

    For the vector, the "IoU" counts a building pixel as right when its predicted vector is within 45 degrees of the target.
    """

    def __init__(self) -> None:
        self.intersection = torch.zeros(len(NAMES))
        self.union = torch.zeros(len(NAMES))
        self.predicted = torch.zeros(len(NAMES))
        self.wanted = torch.zeros(len(NAMES))

    def update(self, logits: Tensor, target: Tensor) -> None:
        """`logits` and `target` (B, 3, S, S): the interior, then the x and y of the vector."""
        want_vector = target[:, 1:3] * 2 - 1
        got_vector = torch.sigmoid(logits[:, 1:3]) * 2 - 1
        inside = want_vector.square().sum(1) > 0.25
        cosine = (want_vector * got_vector).sum(1) / got_vector.square().sum(1).sqrt().clamp(min=1e-6)
        interior = (logits[:, 0] > 0).float(), (target[:, 0] > 0.5).float()  # sigmoid > .5; a soft target counts where it is > .5
        predicted = torch.stack([interior[0], ((cosine > 0.7071) & inside).float()], 1)
        wanted = torch.stack([interior[1], inside.float()], 1)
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


def matched_instances(
    instances: NDArray[np.int32], labels: Sequence[Label], tile_xy: TileXY
) -> tuple[NDArray[np.int32], NDArray[np.float64], int]:
    """The ids of the instances, the IoU of each with the labelled building it matches one to one at IoU > 0.5 (0 for none), and the
    number of labelled buildings. Disjoint instances cannot both pass IoU 0.5 with one building, so whether an instance matches does
    not depend on the others: dropping instances only drops their own matches."""
    parts: dict[int, list[shapely.Geometry]] = {}
    for geometry, value in rasterio.features.shapes(instances, mask=instances > 0):
        parts.setdefault(int(value), []).append(shapely.geometry.shape(geometry))
    wanted = pixel_polygons(labels, tile_xy, instances.shape[-1])
    tree = STRtree(wanted)
    used: set[int] = set()
    ious = np.zeros(len(parts))
    for k, building in enumerate(shapely.union_all(p) for p in parts.values()):
        for j in map(int, tree.query(building)):
            if j in used:
                continue
            overlap = building.intersection(wanted[j]).area
            iou = overlap / (building.area + wanted[j].area - overlap)
            if iou > 0.5:
                used.add(j)
                ious[k] = iou
                break
    return np.array(list(parts), np.int32), ious, len(wanted)


def inside(instances: NDArray[np.int32], margin: int) -> NDArray[np.int32]:
    """The instances of the tile itself, when the maps have `margin` px of its neighbours around them (the strided predictions): a building across the edge is
    found whole on the big maps and cut to the tile here, as the polygons are."""
    return instances[margin : instances.shape[0] - margin, margin : instances.shape[1] - margin] if margin else instances


def match_buildings(maps: NDArray[np.float32], labels: Sequence[Label], tile_xy: TileXY, watershed: Watershed, margin: int = 0) -> TileCounts:
    """Instances from the predicted maps (4, S, S) in [0, 1], matched one to one with the labelled buildings at IoU > 0.5. With a `margin`, the maps are
    the tile with that many px of its neighbours around it, and the buildings are found on all of it and cut to the tile."""
    _, ious, wanted = matched_instances(inside(watershed.instances(maps), margin), labels, tile_xy)
    matched = int((ious > 0).sum())
    return matched, len(ious) - matched, wanted - matched, float(ious.sum())


class Pieces(NamedTuple):
    """A tile's instances split at a size: the counts of the large ones (TileCounts, the false negatives counting every labelled building
    that no large one matches), and of each small one its piece_features and its IoU with the building it matches (0 for none)."""

    large: TileCounts
    features: NDArray[np.float64]  # (small instances, len(KEEP_FEATURES))
    ious: NDArray[np.float64]  # (small instances,)


def tile_pieces(maps: NDArray[np.float32], labels: Sequence[Label], tile_xy: TileXY, watershed: Flowing, below: int, margin: int = 0) -> Pieces:
    """The instances of `watershed` (with the keep rule off) split at `below` px, for fitting the keep rule. With a `margin` (see `match_buildings`) the matches
    are of the buildings cut to the tile, and a building's size and features are those of the whole building."""
    interior, boundary, vector = watershed.split(maps)
    instances = instance_map(interior, boundary, vector, replace(watershed.flow, keep_max_area=0))
    ids, ious, wanted = matched_instances(inside(instances, margin), labels, tile_xy)
    small = np.bincount(instances.ravel(), minlength=int(ids.max(initial=0)) + 1)[ids] < below
    big = ious[~small]
    matched = int((big > 0).sum())
    features = piece_features(instances, interior, boundary, vector * 2 - 1, ids[small])
    return Pieces((matched, len(big) - matched, wanted - matched, float(big.sum())), features, ious[small])


_maps: Maps | None = None  # the maps the workers of a pool read; set before the pool forks, so they share its memory
_margin = 0  # px of neighbours around the tile in those maps, set with them


def shared_array[S: np.generic](dtype: type[S], shape: tuple[int, ...]) -> NDArray[S]:
    """A zeroed array in memory that forked processes share, so the maps are not pickled to them (3 MB per tile)."""
    raw = multiprocessing.RawArray(np.ctypeslib.as_ctypes_type(np.dtype(dtype).char), int(np.prod(shape)))
    return np.frombuffer(raw, dtype).reshape(shape)


def _score(job: Job) -> TileCounts:
    index, labels, tile_xy, watershed = job
    assert _maps is not None
    maps = _maps[index]
    return match_buildings(
        maps if maps.dtype == np.float32 else maps.astype(np.float32) / 255,
        labels,
        tile_xy,
        watershed,
        _margin,
    )


def _pieces(job: tuple[int, Sequence[Label], TileXY, Flowing, int]) -> Pieces:
    index, labels, tile_xy, watershed, below = job
    assert _maps is not None
    maps = _maps[index]
    return tile_pieces(maps if maps.dtype == np.float32 else maps.astype(np.float32) / 255, labels, tile_xy, watershed, below, _margin)


def _init_worker() -> None:
    cv2.setNumThreads(1)  # OpenCV's own thread pool does not survive a fork on macOS, and 24 workers with a pool each would only compete


class PanopticPool:
    """Processes that score tiles whose maps are in `maps` (tiles, 4, S, S), float32 probabilities or uint8 (0..255), with `margin` px of the tile's neighbours around each.

    Fork, not spawn: the workers must see the module global `_maps`, which exists in a forked process only. The pool is
    created after `maps` is set, and the maps may be written to while it runs.
    """

    def __init__(self, maps: Maps, procs: int, margin: int = 0) -> None:
        global _maps, _margin
        _maps, _margin = maps, margin
        self._pool = multiprocessing.get_context("fork").Pool(procs, initializer=_init_worker)

    def submit(self, jobs: Sequence[Job]) -> AsyncResult[list[TileCounts]]:
        """Start scoring `jobs`; `.get()` on the result waits for their TileCounts."""
        return self._pool.map_async(_score, jobs, chunksize=4)

    def map(self, jobs: Sequence[Job]) -> list[TileCounts]:
        return self._pool.map(_score, jobs, chunksize=4)

    def pieces(self, jobs: Sequence[tuple[int, Sequence[Label], TileXY, Flowing, int]]) -> list[Pieces]:
        """`tile_pieces` of each job: the index of the tile's maps, its labels, its coordinates, the watershed, the size that splits."""
        return self._pool.map(_pieces, jobs, chunksize=4)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        global _maps, _margin
        self._pool.terminate()
        _maps, _margin = None, 0  # do not keep the last maps alive after the pool is gone
