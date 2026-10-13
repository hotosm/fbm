"""Remove the parts of labels that lie on the black no-data padding of a tile.

A tile at the edge of an imagery footprint is padded with pure black (0, 0, 0) where the imagery has no pixels, and a
label there outlines nothing. The padding is found as the pixels whose every channel is at most BLACK, in a region that
touches the tile border and has at least MIN_PX pixels (a black roof or shadow inside the imagery does not touch the
border, or is smaller), grown into the touching pixels of at most RIM, which JPEG smears along the padding's edge.

The labels are cut there: a building partly on the padding keeps the rest, one wholly on it is removed, and one whose
remaining part is under MIN_KEEP_M2 is removed too (a sliver along the edge). Confidence is the share of the tile that
is not padding; tiles are never dropped. `info` has `black` (that share), `cut` and `removed` (osm_ids).
"""

import cv2
import numpy as np
import shapely
from rasterio.features import shapes
from shapely.geometry import shape

from pipeline.base import Building, StepResult, TileMeta

BLACK = 2
RIM = 10
MIN_PX = 64
MIN_KEEP_M2 = 1.0


def padding(image: np.ndarray) -> np.ndarray:
    """True on the black no-data padding of an HxWx3 tile (see the module docstring)."""
    brightest = image[..., :3].max(axis=2)
    _, regions, stats, _ = cv2.connectedComponentsWithStats((brightest <= BLACK).astype(np.uint8), connectivity=4)
    on_border = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    seeds = [r for r in on_border if r and stats[r, cv2.CC_STAT_AREA] >= MIN_PX]
    if not seeds:
        return np.zeros(brightest.shape, bool)
    # grow into the dark rim the seeds touch
    _, rim = cv2.connectedComponents((brightest <= RIM).astype(np.uint8), connectivity=4)
    return np.isin(rim, np.unique(rim[np.isin(regions, seeds)]))


def nodata(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: cut the labels out of the tile's black padding (see the module docstring)."""
    black = padding(image)
    share = float(black.mean())
    info: dict = {"black": share, "cut": [], "removed": []}
    if not black.any() or not buildings:
        return StepResult(buildings=buildings, confidence=1.0 - share, info=info)
    area = shapely.union_all([shape(g) for g, _ in shapes(black.astype(np.uint8), mask=black, transform=meta.transform)])
    m2 = 111_320 * np.cos(np.radians((meta.south + meta.north) / 2)) * 110_540  # square metres per square degree
    kept = []
    for b in buildings:
        if not b.geometry.intersects(area):
            kept.append(b)
            continue
        rest = shapely.make_valid(b.geometry.difference(area))
        rest = shapely.union_all([p for p in shapely.get_parts(rest) if p.geom_type in ("Polygon", "MultiPolygon")]) if not rest.is_empty else rest
        if rest.is_empty or rest.area * m2 < MIN_KEEP_M2:
            info["removed"].append(b.osm_id)
        else:
            info["cut"].append(b.osm_id)
            kept.append(Building(b.osm_id, rest))
    return StepResult(buildings=kept, confidence=1.0 - share, info=info)
