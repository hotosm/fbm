"""Correct the shift of single tiles and single buildings where several models agree that it is wrong.

`realign` gives every tile the weighted median of its neighbourhood's measured shifts and every building the shift of
its tile. That is right for most labels, but misregistration is not always smooth (a drone mosaic stitched from flights
that disagree), and a mapper sometimes places one building off. Both are corrected here against an `Ensemble` of
prediction sets, by different models: a single model's outlines have quirks of their own, and fitting a label to them
moves it by about a pixel at random, while where several models agree, the shift is in the imagery.

1. A tile's shift may be one measured on it or on a neighbour instead of the smoothed one: the candidates are the
   tile's own measurement and its 8 neighbours', each confident (`iou_after` at least MIN_OWN_IOU) and more than
   SWITCH_M from the smoothed shift. The best one replaces the smoothed shift when the ensemble's mean IoU with the
   tile's buildings (whole, with their parts on the tiles around it) is at least TILE_GAIN higher with it. The smoothing
   lets the neighbours outvote a tile's own measurement, which undoes the shift of a tile whose imagery is off on its own.
2. A building, once moved by its tile's shift, moves on by up to RADIUS_M when the models agree. Each model scores the
   building at every whole-pixel shift at once (the correlation of `align_shift`) by its local IoU: the overlap with the
   model's predicted building area, over the label and the predicted area within BAND_PX around it. Area that other
   labels cover does not count, so a building does not move onto its neighbour. The score needs no predicted outline
   per building, so it also works where the models merge neighbouring buildings into one, or split one. The search
   starts from where the building is and from where the smoothed shift and no shift would put it (so a building the
   tile's switch moved wrongly can go back). A move needs every model to gain at least GAIN and reach MIN_IOU, and their
   mean to gain at least MEAN_GAIN and reach MEAN_MIN_IOU: a well-delineated target, not just a better one. Of two
   moves onto the same place, the one that ends with the higher IoU wins.
3. A building on a tile whose shift step 1 replaced goes back to where the smoothed shift put it when the models' mean
   local IoU is higher there, without the thresholds of step 2: declining the replacement is no new move. A tile with
   one building far off and one in place would otherwise take the shift that fixes the first and drag the second.

Tested on buildings of well-labelled tiles (unmoved by earlier alignments) of 15 projects in 15 countries, displaced at
random: of buildings displaced one by one by 1-5 m, 41% come back within 0.5 m, against 18% for
matching each building to a single predicted outline; of tiles displaced whole by 2-6 m, 90% of the buildings come
back, against none without step 1. In both, 0.7-1% of the buildings that were not displaced move by more than 0.5 m
(up to 1.2% without step 3).
"""

import gc
import math
import multiprocessing
import os
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from pipeline.base import Key
from pipeline.predictions import PredictionSet
from pipeline.tile import Z, tile_bounds

# U-Net, HOT's DINO model, and the models trained on dataset versions v0.0 and v0.1: the ones whose predicted building area
# lines up with well-placed labels most often (the asymmetric-loss model's outlines rarely match single buildings)
ENSEMBLE = ("unet-efficientnet", "hot-dino-buildings", "dataset-v0.0", "dataset-v0.1")

MIN_OWN_IOU = 0.5
SWITCH_M = 0.5
TILE_GAIN = 0.02
REACH_M = 7.0  # around the buildings a tile's shift is scored on: the largest shift align_shift measures, and a margin

RADIUS_M = 5.0
BAND_PX = 3
GAIN = 0.1
MIN_IOU = 0.5
MEAN_GAIN = 0.2
MEAN_MIN_IOU = 0.7
MAX_SHARED = 0.2  # of two moves whose outlines then overlap by more than this share, only the better is made

WORKERS = min(8, os.cpu_count() or 1)  # each holds its own geometries: more would not fit in memory beside the rest
CHUNK = 256  # tasks per chunk a worker takes

PX_DEG = 360 / 2**Z / 256  # degrees of longitude per pixel of a z19 tile

Shift = tuple[float, float]  # east, north in metres
TileTask = tuple[Key, Sequence[BaseGeometry], list[Shift], Shift]  # tile, its buildings, the shifts to try, the smoothed shift
BuildingTask = tuple[BaseGeometry, Key, list[BaseGeometry], Sequence[Shift], Shift | None]  # outline, home, other labels, starts, back


def metres_per_degree(lat: float) -> tuple[float, float]:
    """East and north, as `align_shift` converts them."""
    return 111_320 * math.cos(math.radians(lat)), 110_540.0


def translate(g: BaseGeometry, shift: Shift) -> BaseGeometry:
    me, mn = metres_per_degree(g.centroid.y)
    return shapely.affinity.translate(g, shift[0] / me, shift[1] / mn)


@dataclass(frozen=True)
class BuildingMove:
    shift: Shift  # on top of the tile's
    iou_before: float  # mean over the models
    iou_after: float


class Ensemble:
    """The prediction sets the corrections must agree with."""

    def __init__(self, names: Iterable[str] | None = None):
        self.sets = [PredictionSet(n) for n in (ENSEMBLE if names is None else names)]

    @lru_cache(maxsize=256)  # noqa: B019 (one ensemble per run; the tasks come in chunks of nearby tiles, so a small cache serves)
    def near(self, key: Key) -> tuple[tuple[list[BaseGeometry], shapely.STRtree], ...]:
        """For each model, its predicted buildings on tile `key` and the 8 around it, of the same project, and an index
        of them. A building the tile borders cut into pieces is joined again."""
        project, x, y = key
        out: list[tuple[list[BaseGeometry], shapely.STRtree]] = []
        for s in self.sets:
            whole: list[BaseGeometry] = []
            cut: list[BaseGeometry] = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (project, x + dx, y + dy) in s:
                        geoms, clipped = s.pieces((project, x + dx, y + dy))
                        for g, c in zip(geoms, clipped, strict=True):
                            (cut if c else whole).append(g)
            joined: list[BaseGeometry] = list(shapely.get_parts(shapely.union_all(cut))) if cut else []
            found = whole + [g for g in joined if g.geom_type == "Polygon"]
            shapely.prepare(found)  # for the point tests of _burn
            out.append((found, shapely.STRtree(found)))
        return tuple(out)

    def tile_scorer(self, geoms: Sequence[BaseGeometry], key: Key) -> Callable[[Shift], float]:
        """A function of a shift: the mean over the models of the IoU of `geoms` (the whole buildings whose home is tile
        `key`, with their parts on the tiles around it) moved by it, with the models' predicted buildings on the 3 x 3
        tiles around `key`. Scored over the tile and as far around it as the buildings reach, plus REACH_M, so a
        building on the border counts whole and the shift does not move it out of view."""
        west, south, east, north = tile_bounds(*key[1:])
        me, mn = metres_per_degree((south + north) / 2)
        bounds = [(west, south, east, north)] + [g.bounds for g in geoms]
        west, south = min(b[0] for b in bounds) - REACH_M / me, min(b[1] for b in bounds) - REACH_M / mn
        east, north = max(b[2] for b in bounds) + REACH_M / me, max(b[3] for b in bounds) + REACH_M / mn
        dy = PX_DEG * me / mn
        shape = (math.ceil((north - south) / dy), math.ceil((east - west) / PX_DEG))
        grid = (west, north, PX_DEG, dy)
        predicted = [_burn(found, grid, shape) for found, _ in self.near(key)]

        def score(shift: Shift) -> float:
            moved = [translate(g, shift) for g in geoms]
            shapely.prepare(moved)
            labels = _burn(moved, grid, shape)
            return float(np.mean([(labels & p).sum() / u if (u := (labels | p).sum()) else 1.0 for p in predicted]))

        return score

    def building_move(
        self, g: BaseGeometry, home: Key, others: list[BaseGeometry], starts: Iterable[Shift] = (), back: Shift | None = None
    ) -> BuildingMove | None:
        """How far building `g` (on tile `home`, already moved by the tile's shift) should move on, if the models agree
        (step 2 of the module docstring); `others` are the labels around it, `starts` the offsets from where it is that
        the search also starts from. Gains are counted from where it is. `back` is the offset to where the smoothed
        shift would have put it, when its tile's shift was replaced (step 3)."""
        if g.is_empty or not g.area:
            return None
        here = self._surfaces(g, home, others)
        if here is None:
            return None
        k = here[0].shape[0] // 2
        base = [s[k, k] for s in here]
        px_m = PX_DEG * metres_per_degree(g.centroid.y)[0]
        best: BuildingMove | None = None
        there = self._surfaces(translate(g, back), home, others) if back is not None and math.hypot(*back) >= px_m / 2 else None
        if back is not None and there is not None and (mean_there := float(np.mean([s[k, k] for s in there]))) > np.mean(base):
            best = BuildingMove(back, float(np.mean(base)), mean_there)
        for start in [(0.0, 0.0), *[s for s in starts if s != (0.0, 0.0)]]:
            surfaces = here if start == (0.0, 0.0) else self._surfaces(translate(g, start), home, others)
            if surfaces is None:
                continue
            mean = np.mean(surfaces, axis=0)
            a, b = np.unravel_index(np.nanargmax(mean), mean.shape)
            shift = (start[0] + (b - k) * px_m, start[1] - (a - k) * px_m)
            if math.hypot(*shift) < px_m / 2:
                continue
            gains = [s[a, b] - b0 for s, b0 in zip(surfaces, base, strict=True)]
            reached = [s[a, b] for s in surfaces]
            if min(gains) < GAIN or min(reached) < MIN_IOU or np.mean(gains) < MEAN_GAIN or np.mean(reached) < MEAN_MIN_IOU:
                continue
            if best is None or mean[a, b] > best.iou_after:
                best = BuildingMove(shift, float(np.mean(base)), float(mean[a, b]))
        return best

    def _surfaces(self, g: BaseGeometry, home: Key, others: list[BaseGeometry]) -> list[NDArray[np.float64]] | None:
        """For each model, the local IoU of `g` for every whole-pixel shift within RADIUS_M, as a (2k + 1) x (2k + 1)
        array, rows north to south, nan outside the disc of the radius; None when `g` covers no pixel."""
        me, mn = metres_per_degree(g.centroid.y)
        px_m = PX_DEG * me
        k = max(1, math.ceil(RADIUS_M / px_m))
        margin = RADIUS_M + (BAND_PX + 1) * px_m
        w, s, e, n = g.bounds
        west, south, east, north = w - margin / me, s - margin / mn, e + margin / me, n + margin / mn
        dy = PX_DEG * me / mn  # square pixels on the ground
        shape = (math.ceil((north - south) / dy), math.ceil((east - west) / PX_DEG))
        grid = (west, north, PX_DEG, dy)
        shapely.prepare(g)
        label = _burn([g], (west - k * PX_DEG, north + k * dy, PX_DEG, dy), (shape[0] + 2 * k, shape[1] + 2 * k))
        if not label.any():
            return None
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND_PX + 1, 2 * BAND_PX + 1))
        band = cv2.dilate(label.astype(np.uint8), disc).astype(bool)  # the label and BAND_PX around it
        free = ~_burn(others, grid, shape)  # what other labels cover does not count
        window = shapely.box(west, south, east, north)
        yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
        outside = (xx**2 + yy**2) * px_m**2 > RADIUS_M**2
        out: list[NDArray[np.float64]] = []
        for predicted, tree in self.near(home):
            inside: list[BaseGeometry] = [predicted[j] for j in tree.query(window)]
            pm = (_burn(inside, grid, shape) & free).astype(np.float32)
            overlap = _correlate(label, pm)
            near = _correlate(band, pm)
            surf = overlap / np.maximum(label.sum() + near - overlap, 1)
            surf[outside] = np.nan
            out.append(surf)
        return out


def _correlate(padded: NDArray[np.bool_], pm: NDArray[np.float32]) -> NDArray[np.float32]:
    """For every shift (dy, dx) in -k..k, at [dy + k, dx + k]: the overlap of `pm` (h x w) with `padded` (h + 2k, w + 2k)
    moved dx right and dy down, as in align_shift's surface."""
    return np.rint(cv2.matchTemplate(padded.astype(np.float32), pm, cv2.TM_CCORR))[::-1, ::-1]


def _burn(geoms: Sequence[BaseGeometry], grid: tuple[float, float, float, float], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """The geometries on a grid with its north-west corner at (west, north) and pixels of (dx, dy) degrees, True for
    the pixels whose centre lies inside one, as rasterio burns them. Tested point by point instead of with rasterio:
    these grids are small and many, and rasterio's overhead per call would be most of the time."""
    west, north, dx, dy = grid
    out = np.zeros(shape, bool)
    for g in geoms:
        # only the pixels under the geometry's bounding box are tested
        w, s, e, n = g.bounds
        c0, c1 = max(0, math.floor((w - west) / dx - 0.5)), min(shape[1], math.ceil((e - west) / dx + 0.5))
        r0, r1 = max(0, math.floor((north - n) / dy - 0.5)), min(shape[0], math.ceil((north - s) / dy + 0.5))
        if c0 >= c1 or r0 >= r1:
            continue
        xs = west + (np.arange(c0, c1) + 0.5) * dx
        ys = north - (np.arange(r0, r1) + 0.5) * dy
        out[r0:r1, c0:c1] |= shapely.contains_xy(g, *np.meshgrid(xs, ys))
    return out


def own_shifts(ensemble: Ensemble, smoothed: Mapping[Key, Shift], measured: Mapping[Key, tuple[Shift, float]], labels: Mapping[Key, Sequence[BaseGeometry]]) -> dict[Key, Shift]:
    """The tiles whose shift is one measured on it or on a neighbour instead of the smoothed one (step 1 of the module
    docstring). `labels` are the whole buildings by home tile (the tile holding most of each), which move with its shift."""
    tasks: list[tuple[Key, TileTask]] = []
    for key, geoms in labels.items():
        if not geoms:
            continue
        smooth = smoothed.get(key, (0.0, 0.0))
        project, x, y = key
        near = (measured.get((project, x + dx, y + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        if candidates := sorted({m[0] for m in near if m is not None and m[1] >= MIN_OWN_IOU and math.dist(m[0], smooth) > SWITCH_M}):
            tasks.append((key, (key, geoms, candidates, smooth)))
    return {key: shift for key, shift in zip([k for k, _ in tasks], _map(ensemble, _tile_shift, tasks), strict=True) if shift is not None}


def _tile_shift(ensemble: Ensemble, task: TileTask) -> Shift | None:
    key, geoms, candidates, smooth = task
    score = ensemble.tile_scorer(geoms, key)
    best = max(candidates, key=score)
    return best if score(best) - score(smooth) >= TILE_GAIN else None


def building_moves(
    ensemble: Ensemble,
    buildings: Mapping[tuple[int, int], tuple[Key, BaseGeometry]],
    starts: Mapping[tuple[int, int], Sequence[Shift]],
    back: Mapping[tuple[int, int], Shift] | None = None,
) -> dict[tuple[int, int], BuildingMove]:
    """The buildings that move on from where their tile's shift put them (steps 2 and 3 of the module docstring), by
    (project, osm_id). `buildings` gives each building's home tile and its outline after the tile's shift, `starts` the
    other places to search from, and `back` where the smoothed shift would have put the buildings of replaced tiles, as
    offsets from there."""
    back = back or {}
    ids = list(buildings)
    tree = shapely.STRtree([buildings[i][1] for i in ids])
    tasks: list[tuple[Key, BuildingTask]] = []
    for i, (project, osm_id) in enumerate(ids):
        home, g = buildings[(project, osm_id)]
        if g.is_empty:
            continue
        reach = g.envelope.buffer(2 * RADIUS_M / metres_per_degree(g.centroid.y)[1])
        others = [buildings[ids[j]][1] for j in tree.query(reach) if j != i and ids[j][0] == project]
        tasks.append((home, (g, home, others, starts.get((project, osm_id), ()), back.get((project, osm_id)))))
    bids = [b for b in ids if not buildings[b][1].is_empty]
    found = {b: m for b, m in zip(bids, _map(ensemble, _building_move, tasks), strict=True) if m is not None}
    # two moves onto the same place: the better one is made
    made: dict[tuple[int, int], BuildingMove] = {}
    cells: dict[tuple[int, int, int], list[BaseGeometry]] = {}  # the targets made so far, by project and 0.001 degree cell
    for bid, move in sorted(found.items(), key=lambda kv: -kv[1].iou_after):
        target = translate(buildings[bid][1], move.shift)
        w, s, e, n = target.bounds
        mine = [(bid[0], cx, cy) for cx in range(math.floor(w * 1000), math.floor(e * 1000) + 1) for cy in range(math.floor(s * 1000), math.floor(n * 1000) + 1)]
        near = {id(t): t for c in mine for t in cells.get(c, [])}.values()
        if any(t.intersects(target) and shapely.intersection(target, t).area > MAX_SHARED * min(target.area, t.area) for t in near):
            continue
        made[bid] = move
        for c in mine:
            cells.setdefault(c, []).append(target)
    return made


def _building_move(ensemble: Ensemble, task: BuildingTask) -> BuildingMove | None:
    g, home, others, starts, back = task
    shapely.prepare(others)  # for the point tests of _burn
    return ensemble.building_move(g, home, others, starts, back)


# the ensemble the forked workers read: the parent loads it and forks, so its arrow buffers are shared, not copied
_shared: Ensemble | None = None


def _single_threaded() -> None:
    """cv2 parallelises on Apple's dispatch queues, which do not survive a fork (a worker crashes in cv2.dilate); the
    workers are the parallelism, so each runs cv2 on one thread."""
    cv2.setNumThreads(0)


def _run_chunk[T, R](fn: Callable[[Ensemble, T], R], chunk: list[T]) -> list[R]:
    assert _shared is not None
    return [fn(_shared, task) for task in chunk]


def _map[T, R](ensemble: Ensemble, fn: Callable[[Ensemble, T], R], tasks: list[tuple[Key, T]]) -> list[R]:
    """`fn(ensemble, task)` for each (tile key, task), in order, on WORKERS processes. The tasks go out in chunks of
    nearby tiles, so a worker's cache of the predictions around a tile serves the chunk."""
    global _shared
    order = sorted(range(len(tasks)), key=lambda i: (tasks[i][0][0], tasks[i][0][1] // 8, tasks[i][0][2] // 8, tasks[i][0]))
    chunks = [[tasks[i][1] for i in order[c : c + CHUNK]] for c in range(0, len(order), CHUNK)]
    if WORKERS <= 1 or len(chunks) <= 1:
        results: list[list[R]] = [[fn(ensemble, t) for t in c] for c in chunks]
    else:
        for s in ensemble.sets:
            s.tiles  # noqa: B018 (loaded before the fork, to be shared)
        _shared = ensemble
        # the parent's objects (every label of the run) are shared with the forked workers until written; freezing
        # keeps the garbage collector from walking them in each worker, which would copy all of them into each
        gc.freeze()
        try:
            with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("fork"), initializer=_single_threaded) as pool:
                # a few chunks in flight per worker: submitting all at once would hold every pickled chunk in memory
                results = []
                pending: deque[Future[list[R]]] = deque()
                for chunk in chunks:
                    pending.append(pool.submit(_run_chunk, fn, chunk))
                    if len(pending) >= 2 * WORKERS:
                        results.append(pending.popleft().result())
                results += [f.result() for f in pending]
        finally:
            _shared = None
            gc.unfreeze()
    ordered = sorted(zip(order, (r for chunk in results for r in chunk), strict=True), key=lambda ir: ir[0])
    return [r for _, r in ordered]
