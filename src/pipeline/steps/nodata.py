"""Remove the parts of labels that lie on the no-data padding of a tile.

A tile at the edge of an imagery footprint is padded with pure black (0, 0, 0), or with pure white (255, 255, 255), where the
imagery has no pixels, and a label there outlines nothing. The padding is found as the pixels whose every channel is at most
BLACK (or at least WHITE), in a region that touches the tile border and has at least MIN_PX pixels, or MIN_PX_WHITE for white
(a black roof or shadow, or a white roof, inside the imagery does not touch the border, or is smaller; white roofs at the edge
of a tile are common, so white has to cover about 5% of the tile), grown into the touching pixels of at most RIM (or at
least 255 - RIM), which JPEG smears along the padding's edge.

The labels are cut there: a building partly on the padding keeps the rest, one wholly on it is removed, and one whose
remaining part is under MIN_KEEP_M2 is removed too (a sliver along the edge). Tiles are never dropped.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from rasterio.features import shapes
from shapely.geometry import shape

from pipeline.base import Building, TileMeta

BLACK = 2  # a pixel is black when every channel is at most this
WHITE = 253  # and white when every channel is at least this
RIM = 10
MIN_PX = 64
MIN_PX_WHITE = 3000  # about 5% of a tile: white roofs at the edge of a tile are common, and are not padding
MIN_KEEP_M2 = 1.0


def _on_border(core: NDArray[np.bool_], grown: NDArray[np.bool_], min_px: int) -> NDArray[np.bool_]:
    """The pixels of `grown` that are connected to a region of `core` of at least `min_px` pixels that touches the border."""
    _, regions, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
    on_border = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    seeds = [r for r in on_border if r and stats[r, cv2.CC_STAT_AREA] >= min_px]
    if not seeds:
        return np.zeros(core.shape, bool)
    _, rim = cv2.connectedComponents(grown.astype(np.uint8), connectivity=4)
    return np.isin(rim, np.unique(rim[np.isin(regions, seeds)]))


def padding(image: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """True on the black or white no-data padding of an HxWx3 tile (see the module docstring)."""
    brightest, darkest = image[..., :3].max(axis=2), image[..., :3].min(axis=2)
    black = _on_border(brightest <= BLACK, brightest <= RIM, MIN_PX)
    white = _on_border(darkest >= WHITE, darkest >= 255 - RIM, MIN_PX_WHITE)
    return black | white


@dataclass(frozen=True)
class NoData:
    buildings: list[Building]  # the labels of the tile without what lay on the padding
    padding: float  # the share of the tile that is padding
    cut: list[int]  # osm_ids of the buildings that lost a part
    removed: list[int]  # osm_ids of the buildings that were wholly or almost wholly on the padding


def nodata(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> NoData:
    """Cut the labels out of the tile's no-data padding (see the module docstring)."""
    pad = padding(image)
    cut: list[int] = []
    removed: list[int] = []
    if not pad.any() or not buildings:
        return NoData(buildings, float(pad.mean()), cut, removed)
    area = shapely.union_all([shape(g) for g, _ in shapes(pad.astype(np.uint8), mask=pad, transform=meta.transform)])
    m2 = 111_320 * np.cos(np.radians((meta.south + meta.north) / 2)) * 110_540  # square metres per square degree
    kept: list[Building] = []
    for b in buildings:
        if not b.geometry.intersects(area):
            kept.append(b)
            continue
        rest = shapely.make_valid(b.geometry.difference(area))
        rest = (
            shapely.union_all([p for p in shapely.get_parts(rest) if p.geom_type in ("Polygon", "MultiPolygon")])
            if not rest.is_empty
            else rest
        )
        if rest.is_empty or rest.area * m2 < MIN_KEEP_M2:
            removed.append(b.osm_id)
        else:
            cut.append(b.osm_id)
            kept.append(Building(b.osm_id, rest))
    return NoData(kept, float(pad.mean()), cut, removed)
