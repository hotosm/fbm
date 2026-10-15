"""Label map to polygons: the buildings a model found on a tile, as WKB in lon/lat like the labels of the dataset."""

from typing import NamedTuple

import numpy as np
import shapely
from rasterio.features import shapes
from shapely.geometry import MultiPolygon, Polygon, shape

from pipeline.tile import Z
from predictions import regular


class Vectorised(NamedTuple):
    instances: list[tuple[int, bytes, float, bool]]  # (instance id, WKB, mean score, touches the tile border)
    foreground_px: int  # pixels of the label map that belong to an instance
    area_px: float  # area of the polygons, in the same pixels


EMPTY = Vectorised([], 0, 0.0)


def lonlat(coords: np.ndarray, x: int, y: int, grid: int) -> np.ndarray:
    """Pixel coordinates on a grid x grid tile (y down) to lon/lat: lon is linear in x, latitude is the inverse of the web-mercator tile arithmetic of pipeline.tile."""
    c = np.asarray(coords, np.float64)
    lon = (x + c[:, 0] / grid) / 2**Z * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + c[:, 1] / grid) / 2**Z))))
    return np.column_stack([lon, lat])


def pixels(coords: np.ndarray, x: int, y: int, grid: int) -> np.ndarray:
    """Lon/lat to pixel coordinates on a grid x grid tile (y down); the inverse of `lonlat`."""
    c = np.asarray(coords, np.float64)
    tile_x = (c[:, 0] + 180) / 360 * 2**Z
    tile_y = (1 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2 * 2**Z
    return np.column_stack([(tile_x - x) * grid, (tile_y - y) * grid])


def mercator(coords: np.ndarray) -> np.ndarray:
    """Lon/lat to web mercator metres (EPSG:3857), what polymetrics measures in."""
    c = np.asarray(coords, np.float64)
    return np.column_stack([6378137.0 * np.radians(c[:, 0]), 6378137.0 * np.log(np.tan(np.pi / 4 + np.radians(c[:, 1]) / 2))])


def vectorise(labels: np.ndarray, score: np.ndarray, x: int, y: int, simplify_px: float, min_hole_px: float = 2.0, regularise: regular.Settings | None = None) -> Vectorised:
    """One polygon (or multipolygon) per instance of `labels` (0 = background), simplified by `simplify_px` pixels (1 px removes the staircase of a pixel outline), holes
    under `min_hole_px` pixels filled, in lon/lat of tile (x, y). The mean of `score` inside the instance is its score.
    With `regularise`, the outlines are `regular.outlines` instead (squared walls, round huts, no overlaps) and `simplify_px` is not used."""
    grid = labels.shape[0]
    n = int(labels.max())
    if n == 0:
        return EMPTY
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    sums = np.bincount(labels.ravel(), weights=score.ravel().astype(np.float64), minlength=n + 1)
    parts: dict[int, list[Polygon]] = {}
    if regularise is not None:
        for value, poly in regular.outlines(labels, regularise).items():
            poly = shapely.set_precision(poly, 1e-3)  # sub-pixel vertices that nearly touch would make the lon/lat polygon invalid
            parts[value] = [p for p in shapely.get_parts(poly) if p.geom_type == "Polygon" and not p.is_empty]
    else:
        for geometry, value in shapes(labels.astype(np.int32), mask=labels > 0):
            poly = shape(geometry)
            poly = poly.simplify(simplify_px, preserve_topology=True) if simplify_px else poly
            parts.setdefault(int(value), []).extend(p for p in getattr(poly, "geoms", [poly]) if p.geom_type == "Polygon" and not p.is_empty)

    def to_lonlat(p: Polygon) -> Polygon:
        holes = [lonlat(np.asarray(h.coords), x, y, grid) for h in p.interiors if Polygon(h).area >= min_hole_px]
        return Polygon(lonlat(np.asarray(p.exterior.coords), x, y, grid), holes)

    out, area = [], 0.0
    for value in sorted(parts):
        ps = parts[value]
        if not ps:
            continue
        bounds = np.array([p.bounds for p in ps])
        x0, y0 = bounds[:, :2].min(axis=0)
        x1, y1 = bounds[:, 2:].max(axis=0)
        area += sum(p.area for p in ps)
        geometry = shapely.make_valid(MultiPolygon([to_lonlat(p) for p in ps]) if len(ps) > 1 else to_lonlat(ps[0]))
        wkb = shapely.to_wkb(geometry, hex=False, output_dimension=2, byte_order=1)
        out.append((value, bytes(wkb), float(sums[value] / counts[value]), bool(x0 <= 0 or y0 <= 0 or x1 >= grid or y1 >= grid)))
    return Vectorised(out, int((labels > 0).sum()), area)
