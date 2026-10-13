"""Part of `pipeline.realign`: move single labels further when one translation lines up a label closely with a building the model found.

The tile shift is smoothed over each tile's neighbourhood, so a building traced off its footprint on its own (or one the
tile shift left behind) is still off. For every building, where the tile shift put it:

1. Take the model's buildings within MAX_SHIFT_M of it (`pipeline.predictions`; a predicted building cut by a tile border
   is joined again from the neighbouring tiles' predictions).
2. For each, find the whole-pixel translation of the label within +-MAX_SHIFT_M that maximises the IoU of the two, on the
   pixel grid of the label's home tile (the tile holding most of it).
3. Move the label onto the predicted building it already lies on most (never onto one it doesn't touch), if the best
   IoU with it is at least MIN_IOU_AFTER while the label now matches no predicted building better than MAX_IOU_BEFORE,
   and only when the move is unambiguous: the best shift is a clear peak (CLEAR_PEAK IoU above any shift at least
   PEAK_AWAY_M from it), and no other predicted building in reach fits the label as well as RIVAL_IOU after its own best
   shift. A predicted building another label already sits on (IoU >= TAKEN_IOU, or covering TAKEN_COVER of it) is
   taken. When two labels want the same building, the one that fits it best gets it. A shift shorter than MIN_SHIFT_M
   is not worth making: the label is already where the building is and only its shape differs. A label is only moved
   when it lies, before and after, on tiles of the dataset: one cut by the edge of the dataset is a piece of a building
   whose rest is unknown, and the predicted building it would move onto may have a label on a tile that is not there.
4. No move may add overlap with another label of the project, at that label's final place; the best fits go first.

Compared with moving onto the best fit of any predicted building in reach, these rules cut moves into other labels to
none and moves onto another building (by a second model, unet-efficientnet) from 5% to 0% on a sample of v1, at half
the moves.

Realign adds the extra shift to the building's tile shift and moves it once. `label_shift.csv` in the output lists every
building moved further, with its IoU before and after and the extra shift in metres.
"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from rasterio import Affine
from shapely import STRtree
from shapely.geometry.base import BaseGeometry

from pipeline.base import Key
from pipeline.dataset import rasterise
from pipeline.layout import CLIP_TOLERANCE
from pipeline.predictions import PredictionSet
from pipeline.steps.align_shift import MAX_SHIFT_M, _iou_surface
from pipeline.tile import tile_bounds, tile_x, tile_y

BuildingKey = tuple[int, int]  # project_id, osm_id

MIN_IOU_AFTER = 0.8  # the shifted label must match a predicted building at least this well
MAX_IOU_BEFORE = 0.75  # and match none this well now
MIN_SHIFT_M = 1.0  # shorter moves change too little to be worth it
CLEAR_PEAK = 0.1  # the best shift must fit this much better than any shift PEAK_AWAY_M or more from it
PEAK_AWAY_M = 1.5
RIVAL_IOU = 0.6  # no other predicted building in reach may fit the label this well after its own best shift
TAKEN_IOU = 0.3  # a predicted building another label matches this well (unshifted) is taken,
TAKEN_COVER = 0.25  # as is one another label covers this share of
OVERLAP_TOL = 1e-3  # share of a label's area: added overlap below this is rounding
TILE_PX = 256  # the pixel grid the IoU is measured on: that of the dataset's tiles
BORDER = 1e-8  # degrees: predicted pieces of two tiles this close are one building cut by the border


def _predicted(predictions: PredictionSet, keys: set[Key]) -> list[BaseGeometry]:
    """The model's buildings on the tiles `keys` and their neighbours, with the pieces cut by a tile border joined."""
    near = {(p, x + dx, y + dy) for p, x, y in keys for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    polys, tile = [], []
    for key in sorted(k for k in near if k in predictions):
        found = predictions.buildings(key)
        polys += found
        tile += [key] * len(found)
    if not polys:
        return []
    parent = list(range(len(polys)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    left, right = STRtree(polys).query(polys, predicate="dwithin", distance=BORDER)
    for i, j in zip(left, right, strict=True):
        if tile[i] != tile[j]:  # within one tile, touching predictions are separate buildings
            parent[root(i)] = root(j)
    groups: dict[int, list[BaseGeometry]] = defaultdict(list)
    for i, g in enumerate(polys):
        groups[root(i)].append(g)
    return [g[0] if len(g) == 1 else shapely.union_all(g) for g in groups.values()]


def _on_tiles(g: BaseGeometry, project: int, tiles: set[Key]) -> bool:
    """Whether every tile `g` reaches is a tile of `project` in `tiles`."""
    west, south, east, north = g.bounds
    t = CLIP_TOLERANCE
    return all(
        (project, x, y) in tiles
        for x in range(tile_x(west + t), tile_x(east - t) + 1)
        for y in range(tile_y(north - t), tile_y(south + t) + 1)
    )


def _iou(a: BaseGeometry, b: BaseGeometry) -> float:
    union = shapely.area(shapely.union(a, b))
    return float(shapely.area(shapely.intersection(a, b)) / union) if union > 0 else 0.0


def best_shift(label: BaseGeometry, target: BaseGeometry, home: Key) -> tuple[float, float, int, int, float]:
    """(IoU unshifted, best IoU, dx, dy, margin): the whole-pixel translation (dx px east, dy px north on the grid of tile
    `home`) within +-MAX_SHIFT_M that maximises the IoU of `label` with `target`, and how much better it fits than the
    best translation at least PEAK_AWAY_M from it."""
    west, south, east, north = tile_bounds(home[1], home[2])
    sx, sy = (east - west) / TILE_PX, (north - south) / TILE_PX  # degrees per pixel
    px_e, px_n = sx * 111_320 * math.cos(math.radians((south + north) / 2)), sy * 110_540
    k = math.ceil(MAX_SHIFT_M / min(px_e, px_n))
    minx, miny, maxx, maxy = np.array([label.bounds, target.bounds]).T
    # the window: both buildings and k px around them, on the pixel grid of the home tile, so a label shifted by up to k px stays in it
    col0 = math.floor((min(minx) - west) / sx) - k
    row0 = math.floor((north - max(maxy)) / sy) - k
    w = math.ceil((max(maxx) - west) / sx) + k - col0
    h = math.ceil((north - min(miny)) / sy) + k - row0
    t = Affine(sx, 0, west + col0 * sx, 0, -sy, north - row0 * sy)
    pm = rasterise([target], (h, w), t)
    om = rasterise([label], (h + 2 * k, w + 2 * k), t * Affine.translation(-k, -k))
    surf = np.nan_to_num(_iou_surface(om, pm, k))
    a, b = np.unravel_index(np.argmax(surf), surf.shape)
    rows, cols = np.mgrid[: surf.shape[0], : surf.shape[1]]
    far = np.hypot((cols - b) * px_e, (rows - a) * px_n) >= PEAK_AWAY_M
    margin = float(surf[a, b] - (surf[far].max() if far.any() else 0.0))
    return float(surf[k, k]), float(surf[a, b]), int(b - k), int(k - a), margin


def _taken(j: int, b: BuildingKey, predicted: list[BaseGeometry], shapes: dict[BuildingKey, BaseGeometry], names: list[BuildingKey], label_tree: STRtree) -> bool:
    """Whether a label other than `b` already sits on predicted building `j`."""
    target = predicted[j]
    for i in label_tree.query(target, predicate="intersects"):
        if names[i] != b:
            g = shapes[names[i]]
            inter = shapely.area(shapely.intersection(g, target))
            if inter / target.area >= TAKEN_COVER or _iou(g, target) >= TAKEN_IOU:
                return True
    return False


def refine(shapes: dict[BuildingKey, BaseGeometry], homes: dict[BuildingKey, Key], known: set[Key], predictions: PredictionSet) -> dict[BuildingKey, dict[str, Any]]:
    """The buildings to move further, from where the tile shift put them (`shapes`, each with its `homes` tile; `known` the
    tiles of the dataset), as the extra (lon, lat) offset in degrees `dx`, `dy` and its `iou_before`, `iou_after`."""
    predicted = _predicted(predictions, known)
    if not predicted:
        return {}
    names = list(shapes)
    pred_tree = STRtree(predicted)
    label_tree = STRtree([shapes[b] for b in names])

    wanted: dict[int, list[tuple[float, BuildingKey, dict[str, Any]]]] = defaultdict(list)
    for b in names:
        g, home = shapes[b], homes[b]
        if not _on_tiles(g, b[0], known):
            continue
        on = pred_tree.query(g, predicate="intersects")
        if not len(on):
            continue
        own = int(max(on, key=lambda j: shapely.area(shapely.intersection(g, predicted[j]))))  # the building it lies on most
        iou0, iou1, dx, dy, margin = best_shift(g, predicted[own], home)
        if iou0 >= MAX_IOU_BEFORE or iou1 < MIN_IOU_AFTER or margin < CLEAR_PEAK:
            continue
        west, south, east, north = tile_bounds(home[1], home[2])
        sx, sy = (east - west) / TILE_PX, (north - south) / TILE_PX
        if math.hypot(dx * sx * 111_320 * math.cos(math.radians((south + north) / 2)), dy * sy * 110_540) < MIN_SHIFT_M:
            continue
        if not _on_tiles(shapely.affinity.translate(g, dx * sx, dy * sy), b[0], known):
            continue
        reach = MAX_SHIFT_M / (111_320 * math.cos(math.radians((south + north) / 2)))
        before, rival = iou0, False
        for j in pred_tree.query(g, predicate="dwithin", distance=reach):
            if j != own:
                other0, other1, *_ = best_shift(g, predicted[j], home)
                before = max(before, other0)
                rival = rival or other1 >= RIVAL_IOU
        if before >= MAX_IOU_BEFORE or rival or _taken(own, b, predicted, shapes, names, label_tree):
            continue
        wanted[own].append((iou1, b, {"iou_before": before, "iou_after": iou1, "dx": dx * sx, "dy": dy * sy}))

    chosen = [max(claims, key=lambda c: c[0]) for claims in wanted.values()]
    # no move may add overlap with another label of the project, at the others' final places; the best fits go first
    final: dict[BuildingKey, BaseGeometry] = {}
    refined: dict[BuildingKey, dict[str, Any]] = {}
    for _, b, info in sorted(chosen, key=lambda c: -c[0]):
        g = shapes[b]
        moved = shapely.affinity.translate(g, info["dx"], info["dy"])
        _, south, _, north = tile_bounds(homes[b][1], homes[b][2])
        reach = 2 * MAX_SHIFT_M / (111_320 * math.cos(math.radians((south + north) / 2)))  # labels moved here from at most this far
        near = [names[i] for i in label_tree.query(shapely.union(g, moved), predicate="dwithin", distance=reach)]
        others = [final.get(o, shapes[o]) for o in near if o != b and o[0] == b[0]]
        overlap_before = sum(shapely.area(shapely.intersection(g, o)) for o in others)
        overlap_after = sum(shapely.area(shapely.intersection(moved, o)) for o in others)
        if overlap_after <= overlap_before + OVERLAP_TOL * shapely.area(g):
            final[b], refined[b] = moved, info
    return refined


def write_csv(path: Path, refined: dict[BuildingKey, dict[str, Any]], homes: dict[BuildingKey, Key]) -> None:
    """`label_shift.csv`: every building `refine` moved, with its home tile, IoU before and after, and the shift in metres."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "osm_id", "tile_x", "tile_y", "iou_before", "iou_after", "east_m", "north_m"])
        for (project, osm_id), m in sorted(refined.items()):
            _, x, y = homes[(project, osm_id)]
            _, south, _, north = tile_bounds(x, y)
            east_m = m["dx"] * 111_320 * math.cos(math.radians((south + north) / 2))
            writer.writerow([project, osm_id, x, y, round(m["iou_before"], 4), round(m["iou_after"], 4), round(east_m, 2), round(m["dy"] * 110_540, 2)])
