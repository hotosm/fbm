"""Remove duplicate label polygons: two outlines of the same building on one tile.

Two labels are a duplicate pair when they overlap by at least MIN_OVERLAP of the smaller one's area and the smaller one
is at least MIN_SIZE_RATIO of the larger one's area. The size condition keeps a small building inside a large one (a shed
in a courtyard, a building part) from counting as a duplicate.

Of a pair, one label is kept:
  - the model sees the building (a predicted building overlaps the pair) -> the label with the higher IoU with the
    predicted building that overlaps the pair most; IoU and not intersection, which would favour the larger label
  - otherwise, or on a tie -> the smaller label
Pairs are resolved from the most to the least overlapping, and a label that was removed takes no further part, so a
cluster of three copies keeps one.

The model is only needed on a tile with a duplicate pair. It is the model of `align_shift`, whose prefetch has usually
predicted the chunk already: this step runs before `align_shift` in `STEPS` and reads those maps without taking them. A
tile that wasn't prefetched (e.g. `--steps dedup`) is predicted on its own.

Confidence is the fraction of the tile's labels that were kept (1.0 for a tile without labels). Tiles are never dropped.
`info` has `removed` (the osm_ids of the removed labels), `by_model` and `by_size` (how many pairs each rule decided).
"""

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from inference.model import predict_image_maps
from inference.postprocess import instance_map, instance_polygons
from pipeline.base import Building, StepResult, TileMeta
from pipeline.steps.align_shift import _maps, _session

MIN_OVERLAP = 0.8  # intersection / area of the smaller label
MIN_SIZE_RATIO = 0.7  # area of the smaller label / area of the larger one; 


def _pairs(geoms: list[BaseGeometry]) -> list[tuple[float, int, int]]:
    """(overlap, i, j) of every duplicate pair, i the smaller label, most overlapping first."""
    areas = [g.area for g in geoms]
    tree = shapely.STRtree(geoms)
    pairs = []
    for a, b in zip(*tree.query(geoms, predicate="intersects"), strict=True):
        if a >= b:
            continue
        i, j = (a, b) if areas[a] <= areas[b] else (b, a)
        if areas[i] <= 0 or areas[i] < MIN_SIZE_RATIO * areas[j]:
            continue
        overlap = geoms[i].intersection(geoms[j]).area / areas[i]
        if overlap >= MIN_OVERLAP:
            pairs.append((overlap, int(i), int(j)))
    return sorted(pairs, reverse=True)


def _iou(a: BaseGeometry, b: BaseGeometry) -> float:
    union = a.union(b).area
    return a.intersection(b).area / union if union > 0 else 0.0


def _predicted(image: np.ndarray, meta: TileMeta) -> list[BaseGeometry]:
    """The model's buildings on the tile, in lon/lat."""
    maps = _maps.get(meta.key) or predict_image_maps(_session(), image)
    return [shapely.make_valid(p) for p in instance_polygons(instance_map(*maps), meta.transform)]


def dedup(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: keep one label of each pair of labels that outline the same building (see the module docstring)."""
    info = {"removed": [], "by_model": 0, "by_size": 0}
    if len(buildings) < 2:
        return StepResult(buildings=buildings, confidence=1.0, info=info)
    geoms = [shapely.make_valid(b.geometry) for b in buildings]
    pairs = _pairs(geoms)
    if not pairs:
        return StepResult(buildings=buildings, confidence=1.0, info=info)

    predicted = _predicted(image, meta)
    removed: set[int] = set()
    for _, i, j in pairs:  # i is the smaller label
        if i in removed or j in removed:
            continue
        both = geoms[i].union(geoms[j])
        touching = [p for p in predicted if p.intersects(both)]
        loser = j  # the larger one, unless the model says otherwise
        if touching:
            match = max(touching, key=lambda p: p.intersection(both).area)
            iou_i, iou_j = _iou(geoms[i], match), _iou(geoms[j], match)
            if iou_i != iou_j:
                loser = j if iou_i > iou_j else i
                info["by_model"] += 1
            else:
                info["by_size"] += 1
        else:
            info["by_size"] += 1
        removed.add(loser)

    info["removed"] = [buildings[k].osm_id for k in sorted(removed)]
    kept = [b for k, b in enumerate(buildings) if k not in removed]
    return StepResult(buildings=kept, confidence=len(kept) / len(buildings), info=info)
