"""The work that makes a sample, on the CPU of a loader process: the images, the target maps and the mask of what a window sees.

A sample is made from the tiles under a window (`windows.Window`): their images are put on one canvas and sampled through the
window (`render_image`), their labels become the 4 target maps (`window_targets`, or `tile_targets` for a tile as it is stored),
and `valid_mask` says how much each pixel counts in the loss. The target maps come from the exact distance of every pixel centre
(i + .5, j + .5) to the building outlines, in pixel units of the S x S image:

    interior  1 inside a building, at least `interior_margin` px from the outline, and not on the border (border < 1)
    border    1 on the outline, falling linearly to 0 at `border_radius` px from it, on both sides
    vector    the unit vector from each building pixel towards the pixel of its building that is farthest from the
              outline, stored as (v + 1) / 2 in two maps; 0.5 outside buildings. A pixel inside two buildings takes the
              one it is deeper in (its distance over the building's largest).

An outline on the edge of the image, or on the edge of what the window sees (between a tile that is there and one that is
not), is where the labels were cut, not where the building ends: the part of an outline within EPS_PX of those `cut` segments
does not count. Only exterior rings count and holes are filled, as in dinov3-hot's `run.py`.

Shapely reads the WKB, joins the pieces of a building, makes a polygon valid and, with the window's bounding box, leaves out
the buildings it cannot see before they are moved into its pixels. OpenCV decodes the images, samples the canvas and paints the
ignore areas.
"""

import math
from collections.abc import Collection, Hashable, Iterable, Mapping, Sequence
from itertools import chain
from typing import TYPE_CHECKING, NamedTuple, NotRequired, TypedDict

import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

if TYPE_CHECKING:
    from .windows import Window

Z = 19  # z19 slippy-map tiles, as in pipeline.tile
EPS_PX = 1e-3  # a ring segment within this of a cut segment is the cut, not an outline



class Label(TypedDict):
    """A row of the `labels` column."""

    geometry: bytes  # WKB in lon/lat
    osm_id: NotRequired[int | None]


type TileXY = tuple[int, int]
type Transform = tuple[float, float, float, float, float, float]  # (a, b, c, d, ox, oy): pixel = [[a, b], [c, d]] @ (map - (ox, oy))


class Rings(NamedTuple):
    """Buildings as closed exterior rings in pixels: ring i is coords[offsets[i]:offsets[i + 1]]."""

    coords: NDArray[np.float64]  # (N, 2)
    offsets: NDArray[np.int64]  # (R + 1,)


# --- the images


def decode_image(data: bytes, size: int) -> NDArray[np.uint8]:
    """A JPEG or PNG -> (size, size, 3) uint8 RGB."""
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("a tile image could not be decoded")
    image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return image  # pyright: ignore[reportReturnType]  # cv2 types its images as MatLike, whatever the dtype


def _tile_grid(window: "Window") -> tuple[list[TileXY], tuple[int, int], tuple[int, int]]:
    """The tiles the window touches, the first of them (x0, y0), and how many columns and rows of tiles that is."""
    needed = window.tiles()
    x0, y0 = min(x for x, _ in needed), min(y for _, y in needed)
    return needed, (x0, y0), (max(x for x, _ in needed) - x0 + 1, max(y for _, y in needed) - y0 + 1)


def _to_canvas(window: "Window", size: int, origin: tuple[int, int], per_tile: int) -> NDArray[np.float64]:
    """The 2 x 3 matrix for cv2.warpAffine(..., WARP_INVERSE_MAP) that takes output pixel (i, j) to the canvas whose pixel
    (0, 0) is the corner of tile `origin` and which has `per_tile` pixels per tile. OpenCV puts pixel centres at integers."""
    linear, offset = window.to_map(size)
    shift = per_tile * (linear @ np.array([0.5, 0.5]) + offset - np.array(origin)) - 0.5
    return np.concatenate([per_tile * linear, shift[:, None]], 1)


def render_image(window: "Window", images: Mapping[TileXY, NDArray[np.uint8]], size: int, per_tile: int) -> NDArray[np.uint8]:
    """What the window sees: (size, size, 3) uint8, black where there is no tile.

    `images` has the tiles that exist, each (per_tile, per_tile, 3). The tiles are put side by side on a canvas, and the
    window's image is sampled from it with a bilinear interpolation, in one step, so that nothing is resampled twice.
    """
    needed, (x0, y0), (columns, rows) = _tile_grid(window)
    canvas = np.zeros((rows * per_tile, columns * per_tile, 3), np.uint8)
    for (x, y), image in images.items():
        if (x, y) in needed:
            canvas[(y - y0) * per_tile : (y - y0 + 1) * per_tile, (x - x0) * per_tile : (x - x0 + 1) * per_tile] = image
    matrix = _to_canvas(window, size, (x0, y0), per_tile)
    return cv2.warpAffine(canvas, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))  # pyright: ignore[reportReturnType]  # cv2 types its images as MatLike, whatever the dtype


# --- lon/lat, the map and the pixels of a window


def tile_lon(x: float) -> float:
    return x / 2**Z * 360 - 180


def tile_lat(y: float) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2**Z))))


def lonlat_to_map(coords: NDArray[np.float64]) -> NDArray[np.float64]:
    """(N, 2) lon/lat in degrees -> (N, 2) map coordinates in tile units at zoom Z (web mercator)."""
    lon, lat = coords[:, 0], np.radians(coords[:, 1])
    return np.stack([(lon + 180) / 360 * 2**Z, (1 - np.arcsinh(np.tan(lat)) / np.pi) / 2 * 2**Z], 1)


def window_transform(window: "Window", size: int) -> Transform:
    """The map -> pixel transform of the window's size x size image."""
    linear, offset = window.to_map(size)
    (a, b), (c, d) = np.linalg.inv(linear)
    return float(a), float(b), float(c), float(d), float(offset[0]), float(offset[1])


def map_to_pixels(points: NDArray[np.float64], transform: Transform) -> NDArray[np.float64]:
    """(N, 2) map coordinates -> pixels. Not `(points - offset) @ inverse.T`: a matrix product can round two equal rows
    differently, depending on where they are in the array, and then the first and the last point of a ring are no longer the same."""
    a, b, c, d, ox, oy = transform
    x, y = points[:, 0] - ox, points[:, 1] - oy
    return np.stack([a * x + b * y, c * x + d * y], 1)


def to_pixels(coords: NDArray[np.float64], window: "Window", size: int) -> NDArray[np.float64]:
    """(N, 2) lon/lat -> (N, 2) pixels of the window's image."""
    return map_to_pixels(lonlat_to_map(coords), window_transform(window, size))


def geometry_to_pixels[G: (BaseGeometry, NDArray[np.object_])](geometry: G, window: "Window", size: int) -> G:
    """A geometry in lon/lat, or an array of them (moved in one go), in the pixels of the window's image."""
    return shapely.transform(geometry, lambda coords: to_pixels(coords, window, size))


# --- what a window sees


def seen_pixels(window: "Window", present: Collection[TileXY], size: int) -> NDArray[np.bool_]:
    """(size, size) bool: the pixels of the window's image that fall on one of the `present` tiles."""
    needed, (x0, y0), (columns, rows) = _tile_grid(window)
    grid = np.zeros((rows, columns), np.uint8)
    for x, y in needed:
        if (x, y) in present:
            grid[y - y0, x - x0] = 1
    matrix = _to_canvas(window, size, (x0, y0), 1)
    return cv2.warpAffine(grid, matrix, (size, size), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0).astype(bool)


def image_edge(size: int) -> NDArray[np.float64]:
    """(4, 4) the sides of the image as segments [x0, y0, x1, y1]."""
    return np.array([[0, 0, size, 0], [size, 0, size, size], [size, size, 0, size], [0, size, 0, 0]], np.float64)


def cut_segments(window: "Window", present: Collection[TileXY], size: int) -> NDArray[np.float64]:
    """(M, 4) segments in pixels where the labels end: the sides of the image, and the edge of what the window sees, which
    is the sides between a tile that it sees and one that it does not."""
    sides: list[tuple[int, int, int, int]] = []
    for x, y in window.tiles():
        if (x, y) in present:
            for (nx, ny), side in (
                ((x, y - 1), (x, y, x + 1, y)),
                ((x + 1, y), (x + 1, y, x + 1, y + 1)),
                ((x, y + 1), (x + 1, y + 1, x, y + 1)),
                ((x - 1, y), (x, y + 1, x, y)),
            ):
                if (nx, ny) not in present:
                    sides.append(side)
    if not sides:
        return image_edge(size)
    ends = map_to_pixels(np.array(sides, np.float64).reshape(-1, 2), window_transform(window, size)).reshape(-1, 4)
    return np.concatenate([image_edge(size), ends])


LOSSES = 3  # interior, border, vector: the channels of `valid_mask`


def paint(polygons: Iterable[BaseGeometry], size: int) -> NDArray[np.bool_]:
    """(size, size) bool: the pixels inside one of `polygons` (in pixels of the image, centres at i + .5), with their holes
    filled; cv2 counts the pixels on the outline too, so an area comes out up to a pixel larger, which is the safe side."""
    out = np.zeros((size, size), np.uint8)
    rings = [
        np.round((np.asarray(part.exterior.coords) - 0.5) * 16).astype(np.int32)  # cv2's pixel centres are at integers; 4 bits of sub-pixel
        for polygon in polygons
        for part in shapely.get_parts(polygon)
        if part.geom_type == "Polygon" and not part.is_empty
    ]
    if rings:
        cv2.fillPoly(out, rings, 1, shift=4)
    return out.astype(bool)


def valid_mask(
    window: "Window", present: Collection[TileXY], size: int, areas: Sequence[tuple[bytes, Sequence[float], bool]] = (), reach: float = 0.0
) -> NDArray[np.float32]:
    """(3, size, size) float32, each pixel's share of the interior, border and vector loss: 1 where the window sees one of the
    `present` tiles and 0 elsewhere, times the weights of every area (WKB polygon in lon/lat, a weight per loss) it lies in.

    A `soft` area has no hard edge: its weight w counts in the polygon itself, and sqrt(w) up to `reach` px (of the image) around it, so
    the loss of an outline that the polygon only covers half of (the border target, a prediction a few pixels off) is not cut. An area that
    is not soft (the first format of the ignore file) counts its weights in the polygon and nowhere else."""
    valid = np.broadcast_to(seen_pixels(window, present, size).astype(np.float32), (LOSSES, size, size)).copy()
    for wkb, weights, soft in areas:
        polygon = geometry_to_pixels(shapely.from_wkb([wkb]), window, size)
        weight = np.asarray(weights, np.float32)[:, None]
        if soft:
            valid[:, paint(shapely.buffer(polygon, reach), size)] *= np.sqrt(weight)
            valid[:, paint(polygon, size)] *= np.sqrt(weight)
        else:
            valid[:, paint(polygon, size)] *= weight
    return valid


# --- labels -> rings in pixels


def label_geometries(labels: Sequence[Label] | None, tile: TileXY) -> list[tuple[Hashable, BaseGeometry]]:
    """The `labels` of a tile (rows with osm_id and WKB geometry) as (identity, geometry).

    The identity of a building is its OSM id, the same on every tile that holds a piece of it. A label without one, or with a
    drawn one (the golden-set editor numbers them 0, -1, ... within a tile), is a building of this tile alone.
    """
    labels = labels or []
    geometries = shapely.from_wkb([label["geometry"] for label in labels])
    return [
        (osm_id if (osm_id := label.get("osm_id") or 0) > 0 else (tile, i), geometry)
        for i, (label, geometry) in enumerate(zip(labels, geometries, strict=True))
    ]


def join_pieces(pieces: Iterable[tuple[Hashable, BaseGeometry]]) -> list[BaseGeometry]:
    """The buildings from the pieces the tiles hold, (identity, geometry in lon/lat): the pieces of a building that the tile
    borders cut are put together again, the pieces with the same identity."""
    by_identity: dict[Hashable, list[BaseGeometry]] = {}
    for identity, geometry in pieces:
        by_identity.setdefault(identity, []).append(geometry)
    return [parts[0] if len(parts) == 1 else shapely.union_all(parts) for parts in by_identity.values()]


def filled_polygons(geometries: Sequence[shapely.Geometry] | NDArray[np.object_]) -> NDArray[np.object_]:
    """The polygons of the geometries without their holes, in order: a building is its outer ring. An invalid geometry is
    mended with buffer(0) first; the parts that are no polygon, or have no area, are left out."""
    geometries = np.array(geometries, dtype=object)
    if not len(geometries):
        return geometries
    invalid = ~shapely.is_valid(geometries)
    if invalid.any():
        geometries[invalid] = shapely.buffer(geometries[invalid], 0)
    parts = shapely.get_parts(geometries)
    kinds, areas = shapely.get_type_id(parts), shapely.area(parts)  # pyright: ignore[reportUnknownMemberType]  # shapely's overloads take untyped **kwargs
    parts = parts[(kinds == shapely.GeometryType.POLYGON) & ~shapely.is_empty(parts) & (areas > 0)]
    return np.asarray(shapely.polygons(shapely.get_exterior_ring(parts)), dtype=object)  # pyright: ignore[reportUnknownMemberType]  # same


def rings_of(polygons: Sequence[shapely.Polygon] | NDArray[np.object_]) -> Rings:
    """The exterior rings of `polygons` as flat arrays."""
    exteriors = shapely.get_exterior_ring(np.array(polygons, dtype=object))  # pyright: ignore[reportUnknownMemberType]  # same
    coords, index = shapely.get_coordinates(exteriors, return_index=True)
    offsets = np.zeros(len(exteriors) + 1, np.int64)
    offsets[1:] = np.cumsum(np.bincount(index, minlength=len(exteriors)))
    return Rings(np.ascontiguousarray(coords, np.float64), offsets)


def pixel_polygons(labels: Sequence[Label] | None, tile_xy: TileXY, size: int) -> list[shapely.Polygon]:
    """The buildings of a tile as polygons in pixels of the size x size image (y down), holes filled. The latitude is
    interpolated linearly over the tile, as the stored tiles are drawn."""
    x0, y0 = tile_xy
    west, north = tile_lon(x0), tile_lat(y0)
    east, south = tile_lon(x0 + 1), tile_lat(y0 + 1)
    scale = np.array([size / (east - west), -size / (north - south)])
    shift = np.array([-west * size / (east - west), north * size / (north - south)])
    geometries = shapely.from_wkb([label["geometry"] for label in labels or []])
    return list(filled_polygons(shapely.transform(geometries, lambda coords: coords * scale + shift)))


def window_rings(buildings: Sequence[BaseGeometry], window: "Window", size: int, reach: float) -> Rings:
    """The buildings (in lon/lat) that come within `reach` px of the window's image, as rings in its pixels. The others are
    left out by their bounding box before they are moved, which is most of them for a window over several tiles."""
    geometries = np.array(buildings, dtype=object)
    if len(geometries):
        linear, offset = window.to_map(size)
        corners = np.array([[-reach, -reach], [size + reach, -reach], [-reach, size + reach], [size + reach, size + reach]])
        (x_lo, y_lo), (x_hi, y_hi) = (corners @ linear.T + offset).min(0), (corners @ linear.T + offset).max(0)
        lon_lo, lon_hi, lat_lo, lat_hi = tile_lon(x_lo), tile_lon(x_hi), tile_lat(y_hi), tile_lat(y_lo)  # y grows to the south
        bounds = shapely.bounds(geometries)  # pyright: ignore[reportUnknownMemberType]  # same
        near = (bounds[:, 0] <= lon_hi) & (bounds[:, 2] >= lon_lo) & (bounds[:, 1] <= lat_hi) & (bounds[:, 3] >= lat_lo)
        geometries = geometry_to_pixels(geometries[near], window, size)
    return rings_of(filled_polygons(geometries))


# --- the target maps


def window_targets(
    window: "Window", labels: Mapping[TileXY, Sequence[Label] | None], size: int, border_radius: float, interior_margin: float
) -> NDArray[np.uint8]:
    """The target maps of a window, (4, size, size) uint8, from the labels of the tiles it sees (by tile)."""
    buildings = join_pieces(chain.from_iterable(label_geometries(tile_labels, tile) for tile, tile_labels in labels.items()))
    rings = window_rings(buildings, window, size, math.ceil(border_radius) + 3)  # 2 px more than the reach of the border, to be sure
    return rasterise(rings, cut_segments(window, labels.keys(), size), size, border_radius, interior_margin)


def tile_targets(labels: Sequence[Label] | None, tile_xy: TileXY, size: int, border_radius: float, interior_margin: float) -> NDArray[np.uint8]:
    """The target maps of a tile as it is stored: (4, size, size) uint8, interior, border and the two vector maps, as 0..255."""
    return rasterise(rings_of(pixel_polygons(labels, tile_xy, size)), image_edge(size), size, border_radius, interior_margin)


def rasterise(rings: Rings, cut: NDArray[np.float64], size: int, border_radius: float, interior_margin: float) -> NDArray[np.uint8]:
    """The target maps of buildings given as rings in pixels: (4, size, size) uint8, interior, border and the two vector maps.
    `cut` (M, 4) are the segments where an outline does not count, because the labels were cut there and the building goes on."""
    cut = np.asarray(cut, np.float64).reshape(-1, 4)
    strip = shapely.MultiLineString(list(cut.reshape(-1, 2, 2))).buffer(EPS_PX) if len(cut) else None
    interior = np.zeros((size, size), np.float32)
    border = np.zeros((size, size), np.float32)
    depth = np.zeros((size, size), np.float32)  # how deep the pixel is in the building its vector belongs to
    vector = np.zeros((2, size, size), np.float32)
    margin = int(np.ceil(border_radius)) + 1  # beyond this a building cannot change the border
    for start, stop in zip(rings.offsets[:-1], rings.offsets[1:], strict=True):
        ring = rings.coords[start:stop]
        window = _window(ring, margin, size)
        if window is None:
            continue
        rows, cols = window
        xs, ys = np.meshgrid(np.arange(int(cols.start), int(cols.stop)) + 0.5, np.arange(int(rows.start), int(rows.stop)) + 0.5)
        building = shapely.Polygon(ring)
        shapely.prepare(building)
        outline = building.exterior if strip is None else building.exterior.difference(strip)
        inside = shapely.contains_xy(building, xs.ravel(), ys.ravel())
        distance = _distance(xs.ravel(), ys.ravel(), _segments(outline))
        tent = np.clip(1 - distance / border_radius, 0, 1).reshape(xs.shape)  # on both sides of the outline
        core = (inside & (distance >= interior_margin)).reshape(xs.shape)
        border[window] = np.maximum(border[window], tent)
        interior[window] = np.maximum(interior[window], core)
        _point_to_centre(depth, vector, window, xs, ys, inside, distance)
    interior *= border < 1
    maps = np.stack([interior, border, (vector[0] + 1) / 2, (vector[1] + 1) / 2])
    return np.rint(maps * 255).astype(np.uint8)


def _window(ring: NDArray[np.float64], margin: int, size: int) -> tuple[slice, slice] | None:
    """Rows and columns around a building that its outline can change; None if they are outside the image."""
    (x_lo, y_lo), (x_hi, y_hi) = ring.min(0), ring.max(0)
    cols = slice(max(int(x_lo) - margin, 0), min(int(x_hi) + margin + 1, size))
    rows = slice(max(int(y_lo) - margin, 0), min(int(y_hi) + margin + 1, size))
    if cols.start >= cols.stop or rows.start >= rows.stop:
        return None
    return rows, cols


def _segments(lines: BaseGeometry) -> NDArray[np.float64]:
    """(K, 4) the segments [x0, y0, x1, y1] of a (multi)line string."""
    coords, index = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
    same = index[:-1] == index[1:]
    return np.concatenate([coords[:-1][same], coords[1:][same]], 1)


def _distance(x: NDArray[np.floating], y: NDArray[np.floating], segments: NDArray[np.float64]) -> NDArray[np.float64]:
    """The distance of each point to the nearest of `segments` (inf without any), with GEOS's point-to-segment formula, as
    shapely.distance computes it, but without making a point for every pixel."""
    best = np.full(len(x), np.inf)
    step = max(1, (1 << 18) // max(len(x), 1))  # segments at a time, so that a large building takes a few MB
    px, py = x[:, None], y[:, None]
    for first in range(0, len(segments), step):
        ax, ay, bx, by = (segments[first : first + step, k][None] for k in range(4))
        ex, ey = bx - ax, by - ay
        length2 = ex * ex + ey * ey
        to_a = np.sqrt((px - ax) * (px - ax) + (py - ay) * (py - ay))
        to_b = np.sqrt((px - bx) * (px - bx) + (py - by) * (py - by))
        with np.errstate(divide="ignore", invalid="ignore"):
            along = ((px - ax) * ex + (py - ay) * ey) / length2
            across = np.abs(((ay - py) * ex - (ax - px) * ey) / length2) * np.sqrt(length2)
        distance = np.where((length2 == 0) | (along <= 0), to_a, np.where(along >= 1, to_b, across))
        best = np.minimum(best, distance.min(1))
    return best


def _point_to_centre(
    depth: NDArray[np.float32],
    vector: NDArray[np.float32],
    window: tuple[slice, slice],
    xs: NDArray[np.floating],
    ys: NDArray[np.floating],
    inside: NDArray[np.bool_],
    distance: NDArray[np.float64],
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
