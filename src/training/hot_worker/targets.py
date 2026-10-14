"""The 4 target maps of a tile, from its labels.

The interior seeds and the perimeter of dinov3-hot's `run.py`, but from the exact distance of every pixel centre to the
building outlines instead of from a rasterised instance mask. `run.py` fills the polygons at integer pixel coordinates
(up to 1 px off) and erodes on the pixel grid, which can close a thin gap between two buildings and moves every outline.
Here the polygons are used as they are, in pixel units of the S x S image:

    interior  1 inside a building, at least `interior_margin` px from the outline
    border    1 on the outline, falling linearly to 0 at `border_radius` px from it, on both sides
    vector    the unit vector from each building pixel towards the pixel of its building that is farthest from the
              outline, stored as (v + 1) / 2 in two maps; 0.5 outside buildings

The outline of a piece that the tile border cut leaves out the cut itself: the cut is no building edge. Only exterior
rings count and holes are filled, as in `run.py`.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import shapely
from shapely import wkb
from shapely.affinity import affine_transform
from shapely.geometry.base import BaseGeometry

Z = 19  # z19 slippy-map tiles, as in pipeline.tile
EPS_PX = 1e-3  # a ring segment within this of the tile border is the cut, not an outline

type Label = Mapping[str, Any]  # a row of the `labels` column: `geometry` is WKB in lon/lat
type TileXY = tuple[int, int]


def tile_lon(x: float) -> float:
    return x / 2**Z * 360 - 180


def tile_lat(y: float) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2**Z))))


def pixel_polygons(labels: Sequence[Label] | None, tile_xy: TileXY, size: int) -> list[shapely.Polygon]:
    """The buildings of a tile as polygons in pixels of the size x size image (y down), holes filled."""
    x0, y0 = tile_xy
    west, north = tile_lon(x0), tile_lat(y0)
    east, south = tile_lon(x0 + 1), tile_lat(y0 + 1)
    to_pixels = [
        size / (east - west),
        0,
        0,
        -size / (north - south),
        -west * size / (east - west),
        north * size / (north - south),
    ]
    return [polygon for label in labels or [] for polygon in filled_polygons(affine_transform(wkb.loads(label["geometry"]), to_pixels))]


def filled_polygons(geometry: BaseGeometry) -> list[shapely.Polygon]:
    """The polygons of a geometry without their holes: a building is its outer ring."""
    geometry = geometry if geometry.is_valid else geometry.buffer(0)
    parts = shapely.get_parts(geometry)
    return [shapely.Polygon(part.exterior) for part in parts if part.geom_type == "Polygon" and not part.is_empty and part.area > 0]


def _window(bounds: tuple[float, float, float, float], margin: int, size: int) -> tuple[slice, slice] | None:
    """Rows and columns around a building that its outline can change; None if they are outside the tile."""
    x_lo, y_lo, x_hi, y_hi = bounds
    cols = slice(max(int(x_lo) - margin, 0), min(int(x_hi) + margin + 1, size))
    rows = slice(max(int(y_lo) - margin, 0), min(int(y_hi) + margin + 1, size))
    if cols.start >= cols.stop or rows.start >= rows.stop:
        return None
    return rows, cols


def _point_to_centre(
    depth: np.ndarray,
    vector: np.ndarray,
    window: tuple[slice, slice],
    xs: np.ndarray,
    ys: np.ndarray,
    inside: np.ndarray,
    distance: np.ndarray,
) -> None:
    """Write the vector towards this building's centre into `vector`, where the pixel is deeper in it than in any building before."""
    shape = xs.shape
    dist = distance.reshape(shape).astype(np.float32)
    inner = inside.reshape(shape) & np.isfinite(dist)
    if not inner.any():
        return
    peak = dist[inner].max()
    if peak <= 0:
        return
    relative_depth = np.where(inner, dist / peak, 0).astype(np.float32)  # 1 at the pixel farthest from the outline
    take = relative_depth > depth[window]  # a pixel inside two buildings goes to the one it is deeper in
    depth[window] = np.where(take, relative_depth, depth[window])
    # towards the farthest pixel; the cut of the tile border is no outline, so the centre of a cut building leans towards the cut
    far = np.argmax(np.where(inner, dist, -1))
    cx, cy = xs.reshape(-1)[far], ys.reshape(-1)[far]
    dx, dy = cx - xs, cy - ys
    norm = np.hypot(dx, dy)
    norm[norm == 0] = 1
    write = take & inner
    vector[0][window] = np.where(write, dx / norm, vector[0][window])
    vector[1][window] = np.where(write, dy / norm, vector[1][window])


def rasterise(labels: Sequence[Label] | None, tile_xy: TileXY, size: int, border_radius: float, interior_margin: float) -> np.ndarray:
    """The target maps of a tile: (4, size, size) uint8, interior, border and the two vector maps, as 0..255."""
    return rasterise_polygons(pixel_polygons(labels, tile_xy, size), size, border_radius, interior_margin)


def edge_of_image(size: int) -> BaseGeometry:
    """Where the image ends, as a thin strip: an outline there is where the labels were cut, not where a building ends."""
    return shapely.box(0, 0, size, size).exterior.buffer(EPS_PX)


def rasterise_polygons(
    buildings: Sequence[shapely.Polygon],
    size: int,
    border_radius: float,
    interior_margin: float,
    cut: BaseGeometry | None = None,
) -> np.ndarray:
    """The target maps of buildings given as polygons in pixels: (4, size, size) uint8, interior, border and the two vector maps.

    `cut` is where an outline does not count, because the labels were cut there and the building goes on: the edge of
    the image, unless it is given.
    """
    cut = edge_of_image(size) if cut is None else cut
    interior = np.zeros((size, size), np.float32)
    border = np.zeros((size, size), np.float32)
    depth = np.zeros((size, size), np.float32)  # how deep the pixel is in the building its vector belongs to
    vector = np.zeros((2, size, size), np.float32)
    margin = int(np.ceil(border_radius)) + 1  # beyond this a building cannot change the border
    for building in buildings:
        window = _window(building.bounds, margin, size)
        if window is None:
            continue
        rows, cols = window
        xs, ys = np.meshgrid(
            np.arange(cols.start, cols.stop) + 0.5,
            np.arange(rows.start, rows.stop) + 0.5,
        )
        points = shapely.points(xs.ravel(), ys.ravel())
        outline = building.exterior.difference(cut)
        inside = shapely.contains(building, points)
        distance = shapely.distance(outline, points) if not outline.is_empty else np.full(len(points), np.inf)
        tent = np.clip(1 - distance / border_radius, 0, 1).reshape(xs.shape)  # on both sides of the outline
        core = (inside & (distance >= interior_margin)).reshape(xs.shape)
        border[window] = np.maximum(border[window], tent)
        interior[window] = np.maximum(interior[window], core)
        _point_to_centre(depth, vector, window, xs, ys, inside, distance)
    interior *= border < 1
    maps = np.stack([interior, border, (vector[0] + 1) / 2, (vector[1] + 1) / 2])
    return np.rint(maps * 255).astype(np.uint8)
