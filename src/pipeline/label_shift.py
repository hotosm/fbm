"""Part of `pipeline.realign`: move single labels further when one translation lines up a label closely with a building the model found.

The tile shift is smoothed over each tile's neighbourhood, so a building traced off its footprint on its own (or one the
tile shift left behind) is still off. For every building, where the tile shift put it:

1. Take the model's buildings within MAX_SHIFT_M of it (`pipeline.predictions`; a predicted building cut by a tile border
   is joined again from the neighbouring tiles' predictions).
2. For each, find the whole-pixel translation of the label within +-MAX_SHIFT_M that maximises the IoU of the two, on the
   pixel grid of the label's home tile (the tile holding most of it).
3. Move the label if the best IoU is at least MIN_IOU_AFTER while the label now matches no predicted building better
   than MAX_IOU_BEFORE, and that building is not already the one another label sits on (zero-shift IoU >= OWNED_IOU).
   When two labels want the same building, the one that fits it best gets it. A shift shorter than MIN_SHIFT_M is not
   worth making: the label is already where the building is and only its shape differs. A label is only moved when it
   lies, before and after, on tiles of the dataset: one cut by the edge of the dataset is a piece of a building whose
   rest is unknown, and the predicted building it would move onto may have a label on a tile that is not there.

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
OWNED_IOU = 0.5  # a predicted building another label already matches this well (unshifted) is taken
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


def best_shift(label: BaseGeometry, target: BaseGeometry, home: Key) -> tuple[float, float, int, int]:
    """(IoU unshifted, best IoU, dx, dy): the whole-pixel translation (dx px east, dy px north on the grid of tile `home`)
    within +-MAX_SHIFT_M that maximises the IoU of `label` with `target`."""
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
    return float(surf[k, k]), float(surf[a, b]), int(b - k), int(k - a)


def refine(shapes: dict[BuildingKey, BaseGeometry], homes: dict[BuildingKey, Key], known: set[Key], predictions: PredictionSet) -> dict[BuildingKey, dict[str, Any]]:
    """The buildings to move further, from where the tile shift put them (`shapes`, each with its `homes` tile; `known` the
    tiles of the dataset), as the extra (lon, lat) offset in degrees `dx`, `dy` and its `iou_before`, `iou_after`."""
    predicted = _predicted(predictions, known)
    if not predicted:
        return {}
    names = list(shapes)
    pred_tree = STRtree(predicted)

    # how well each predicted building is matched by the labels on it, and by which
    owner: dict[int, list[tuple[float, BuildingKey]]] = defaultdict(list)
    for i, j in zip(*pred_tree.query([shapes[b] for b in names], predicate="intersects"), strict=True):
        owner[int(j)].append((_iou(shapes[names[i]], predicted[j]), names[i]))

    wanted: dict[int, list[tuple[float, BuildingKey, dict[str, Any]]]] = defaultdict(list)
    for b in names:
        home = homes[b]
        if not _on_tiles(shapes[b], b[0], known):
            continue
        west, south, east, north = tile_bounds(home[1], home[2])
        reach = MAX_SHIFT_M / (111_320 * math.cos(math.radians((south + north) / 2)))
        before, best = 0.0, None
        for j in pred_tree.query(shapes[b], predicate="dwithin", distance=reach):
            iou0, iou1, dx, dy = best_shift(shapes[b], predicted[j], home)
            before = max(before, iou0)
            if best is None or iou1 > best[0]:
                best = (iou1, int(j), dx, dy)
        if best is None or before >= MAX_IOU_BEFORE or best[0] < MIN_IOU_AFTER:
            continue
        iou1, j, dx, dy = best
        sx, sy = (east - west) / TILE_PX, (north - south) / TILE_PX
        if math.hypot(dx * sx * 111_320 * math.cos(math.radians((south + north) / 2)), dy * sy * 110_540) < MIN_SHIFT_M:
            continue
        if not _on_tiles(shapely.affinity.translate(shapes[b], dx * sx, dy * sy), b[0], known):
            continue
        if any(iou >= OWNED_IOU for iou, other in owner[j] if other != b):
            continue
        wanted[j].append((iou1, b, {"iou_before": before, "iou_after": iou1, "dx": dx * sx, "dy": dy * sy}))

    return {b: info for claims in wanted.values() for _, b, info in [max(claims, key=lambda c: c[0])]}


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
