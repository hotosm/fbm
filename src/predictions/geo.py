"""Label map to polygons: the buildings a model found on a tile, as WKB in lon/lat like the labels of the dataset. Instances from
`postprocess_vector.instance_map`, outlines from `predictions.regular`."""

from typing import NamedTuple

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry

from inference import postprocess_vector
from pipeline.tile import Z
from predictions import regular


class Vectorised(NamedTuple):
    instances: list[tuple[int, bytes, float, bool]]  # (instance id, WKB, mean score, touches the tile border)
    foreground_px: int  # pixels of the label map that belong to an instance
    area_px: float  # area of the polygons, in the same pixels


EMPTY = Vectorised([], 0, 0.0)


def lonlat(coords: NDArray[np.number], x: int, y: int, grid: int) -> NDArray[np.float64]:
    """Pixel coordinates on a grid x grid tile (y down) to lon/lat: lon is linear in x, latitude is the inverse of the web-mercator tile arithmetic of pipeline.tile."""
    c = np.asarray(coords, np.float64)
    lon = (x + c[:, 0] / grid) / 2**Z * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + c[:, 1] / grid) / 2**Z))))
    return np.column_stack([lon, lat])


def pixels(coords: NDArray[np.number], x: int, y: int, grid: int) -> NDArray[np.float64]:
    """Lon/lat to pixel coordinates on a grid x grid tile (y down); the inverse of `lonlat`."""
    c = np.asarray(coords, np.float64)
    tile_x = (c[:, 0] + 180) / 360 * 2**Z
    tile_y = (1 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2 * 2**Z
    return np.column_stack([(tile_x - x) * grid, (tile_y - y) * grid])


def mercator(coords: NDArray[np.number]) -> NDArray[np.float64]:
    """Lon/lat to web mercator metres (EPSG:3857), what polymetrics measures in."""
    c = np.asarray(coords, np.float64)
    return np.column_stack([6378137.0 * np.radians(c[:, 0]), 6378137.0 * np.log(np.tan(np.pi / 4 + np.radians(c[:, 1]) / 2))])


MIN_PIECE_PX = 4.0  # px² of the tile's grid: a building cut by the edge of a padded map leaves no smaller piece in the tile
BORDER_EPS = 1e-6  # px from the tile edge that still counts as touching it (the regular outlines are on a 1e-3 px grid)
DESCRIBE = "predictions.regular (Python: OpenCV, rasterio, Shapely)"  # what made the polygons, for the provenance of the files


def polygonal(g: BaseGeometry) -> MultiPolygon:
    """The polygons of what an intersection left (it may also leave lines and points along the cut)."""
    return MultiPolygon([p for p in shapely.get_parts(g) if isinstance(p, Polygon) and not p.is_empty])


def vectorise(
    labels: NDArray[np.integer],
    score: NDArray[np.floating],
    x: int,
    y: int,
    simplify_px: float,
    min_hole_px: float = 2.0,
    regularise: regular.Settings | None = None,
    margin: int = 0,
) -> Vectorised:
    """One polygon (or multipolygon) per instance of `labels` (0 = background), simplified by `simplify_px` pixels (1 px removes the staircase of a pixel outline), holes
    under `min_hole_px` pixels filled, in lon/lat of tile (x, y). The mean of `score` inside the instance is its score.
    With `regularise`, the outlines are regular instead (squared walls, round huts, no overlaps) and `simplify_px` is not used.
    With `margin`, `labels` is the tile and `margin` px around it on every side (the maps of its neighbours): the buildings are those of the whole map, so a building
    across the tile's edge is the same shape from either tile, and what is in the tile of them is the polygon, cut at the edge (`is_clipped`). `score` is the mean over the whole building."""
    labels = np.asarray(labels, np.int32)
    h, w = labels.shape[0] - 2 * margin, labels.shape[1] - 2 * margin
    n = int(labels.max(initial=0))
    if n <= 0:
        return EMPTY
    flat = labels.ravel()
    counts = np.bincount(flat, minlength=n + 1)
    sums = np.bincount(flat, weights=np.asarray(score, np.float64).ravel(), minlength=n + 1)
    if regularise is not None:  # to a 1e-3 px grid, so sub-pixel vertices that nearly touch can't make it invalid
        found: list[regular.Outline] = [(k, shapely.set_precision(g, 1e-3)) for k, g in regular.outlines(labels, regularise)]  # pyright: ignore[reportUnknownMemberType]  # shapely's stub
    else:
        found = regular.pixel_outlines(labels, simplify_px)
    out: list[tuple[int, bytes, float, bool]] = []
    area = 0.0
    if margin:
        tile = box(margin, margin, margin + w, margin + h)
        found = [
            (k, shapely.transform(polygonal(shapely.make_valid(g).intersection(tile)), lambda c: c - margin)) for k, g in found
        ]  # a simplified outline may touch itself
    for k, g in found:
        parts = [
            Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area >= min_hole_px])
            for p in regular.polygons(g)
            if p.area > (MIN_PIECE_PX if margin else 0)
        ]
        if not parts:
            continue
        area += sum(p.area for p in parts)
        x0, y0, x1, y1 = MultiPolygon(parts).bounds
        border = x0 <= BORDER_EPS or y0 <= BORDER_EPS or x1 >= w - BORDER_EPS or y1 >= h - BORDER_EPS
        g = shapely.transform(MultiPolygon(parts), lambda c: lonlat(c, x, y, w))
        if not g.is_valid:  # pieces of one building that touch or overlap after simplifying
            g = MultiPolygon(regular.polygons(shapely.make_valid(g)))
        if g.is_empty:
            continue
        g = g.geoms[0] if len(g.geoms) == 1 else g
        out.append((k, shapely.to_wkb(g, byte_order=1, output_dimension=2, flavor="iso"), float(sums[k] / max(counts[k], 1)), border))
    return Vectorised(out, int(np.count_nonzero(labels[margin : margin + h, margin : margin + w])), area)


def vectorise_maps(
    maps: np.ndarray, x: int, y: int, flow: postprocess_vector.Settings, simplify_px: float, regularise: regular.Settings | None = None
) -> Vectorised:
    """`vectorise` of the instances `postprocess_vector.instance_map` finds in uint8 maps [4, grid, grid] (value / 255), scored with the interior probability."""
    p = np.asarray(maps).astype(np.float32) / np.float32(255)
    return vectorise(postprocess_vector.instance_map(p[0], p[1], p[2:4], flow), p[0], x, y, simplify_px, regularise=regularise)
