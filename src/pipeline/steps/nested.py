"""Remove small labels that lie inside a larger label: slivers and stray clicks drawn on top of a building.

A label is removed when it is smaller than MAX_AREA_M2, at least MIN_INSIDE of its area lies inside one other label, and
that label is at least MIN_HOST_RATIO times larger. A small label on its own is always kept, whatever its size: a 4-10 m²
polygon is often a hut, which the model already finds poorly, so it isn't judged by its size alone. A hole in the
larger label (a courtyard) is not inside it, so a shed in a courtyard is kept.

The size ratio keeps two outlines of about the same size (two copies of one building): which one is right is not a
question of size. The rule is geometric only, without the model.

Confidence is the fraction of the tile's labels that were kept (1.0 for a tile without labels). Tiles are never dropped.
`info` has `removed`, the osm_ids of the removed labels.
"""

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, StepResult, TileMeta

MAX_AREA_M2 = 10.0  # labels smaller than this can be removed
MIN_INSIDE = 0.8  # share of the small label's area that lies inside the larger one
MIN_HOST_RATIO = 2.0  # area of the larger label / area of the small one


def _m2_per_deg2(meta: TileMeta) -> float:
    lat = (meta.south + meta.north) / 2
    return 111_320 * np.cos(np.radians(lat)) * 110_540


def nested(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: remove small labels inside a larger label (see the module docstring)."""
    info: dict[str, object] = {"removed": []}
    if len(buildings) < 2:
        return StepResult(buildings=buildings, confidence=1.0, info=info)
    geoms: list[BaseGeometry] = [shapely.make_valid(b.geometry) for b in buildings]
    areas = np.array([g.area for g in geoms])
    small = np.flatnonzero((areas > 0) & (areas * _m2_per_deg2(meta) < MAX_AREA_M2))
    if not len(small):
        return StepResult(buildings=buildings, confidence=1.0, info=info)

    tree = shapely.STRtree(geoms)
    removed: set[int] = set()
    for i in small:
        hits: list[int] = tree.query(geoms[i], predicate="intersects").tolist()
        for j in hits:
            if j == i or areas[j] < MIN_HOST_RATIO * areas[i]:
                continue
            inside: BaseGeometry = geoms[i].intersection(geoms[j])
            if inside.area >= MIN_INSIDE * areas[i]:
                removed.add(int(i))
                break

    info["removed"] = [buildings[k].osm_id for k in sorted(removed)]
    kept = [b for k, b in enumerate(buildings) if k not in removed]
    return StepResult(buildings=kept, confidence=len(kept) / len(buildings), info=info)
