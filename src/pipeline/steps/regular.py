"""Make the label outlines regular: walls snapped square to each building's axis, round huts round, no overlaps.

The labels are burnt into an instance map on the tile grid, one id per building (a building drawn later covers an earlier
one where they overlap), and `predictions.regular.outlines` makes each instance's outline, the same recipe as
`make-predictions --regularise`. A building keeps its osm_id. One whose instance vanishes (covered by others, or under the
recipe's minimum area) is removed. Confidence is the mean ratio of the smaller to the larger area of each building's new
outline and its pixels before; tiles are never dropped. `info` has `area_ratio` (that mean) and `removed` (osm_ids).

A final step: it must see the labels after they are moved, and run before `nodata`, so a snapped wall can't reach back
onto the padding.
"""

import numpy as np
import shapely
from rasterio.features import rasterize

from pipeline.base import Building, StepResult, TileMeta
from predictions import regular as recipe


def regular(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: regular label outlines (see the module docstring)."""
    if not buildings:
        return StepResult(buildings=buildings, confidence=1.0, info={"area_ratio": 1.0, "removed": []})
    shapes = [(b.geometry, i) for i, b in enumerate(buildings, 1) if not b.geometry.is_empty]
    labels = rasterize(shapes, out_shape=(meta.height, meta.width), transform=meta.transform, dtype=np.int32) if shapes else np.zeros((meta.height, meta.width), np.int32)
    found = recipe.outlines(labels)
    t = meta.transform
    kept, removed, ratios = [], [], []
    for i, b in enumerate(buildings, 1):
        if i not in found:
            removed.append(b.osm_id)
            continue
        px = shapely.set_precision(found[i], 1e-3)  # sub-pixel vertices that nearly touch would make the lon/lat polygon invalid
        area = float(np.count_nonzero(labels == i))
        if area:
            ratios.append(min(px.area, area) / max(px.area, area))
        geometry = shapely.make_valid(shapely.affinity.affine_transform(px, [t.a, t.b, t.d, t.e, t.c, t.f]))
        parts = [p for p in shapely.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
        if not parts:
            removed.append(b.osm_id)
            continue
        kept.append(Building(b.osm_id, parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)))
    ratio = float(np.mean(ratios)) if ratios else 1.0
    return StepResult(buildings=kept, confidence=ratio, info={"area_ratio": ratio, "removed": removed})
