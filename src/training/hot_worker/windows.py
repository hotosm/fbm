"""Windows on the map: a view of the dataset that is shifted, zoomed out or rotated against the tile it is made for.

A tile is one z19 map tile. A window is a square on the map, in units of tiles (x right, y down), given by its centre, its
side and its angle. The training image is what the window sees, rendered at S x S pixels from the tiles under it, and its
targets are made from the labels of those tiles. Where there is no tile, the window sees nothing: those pixels are not seen,
the image is black there and the loss leaves them out.

The tiles under a window are the tiles of the same project in the same split that the dataset has. Other tiles of the project
are not there to look at (they have no labels, and a tile of another split must not leak into training).
"""

import math
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
from shapely import wkb
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from .targets import Label, TileXY, Z

MIN_VALID = 0.6  # the share of a window that has to be seen; a window with less is drawn again
TRIES = 8  # windows drawn before the tile itself is used


@dataclass(frozen=True)
class Window:
    """The square on the map that a training image shows, in tile units."""

    cx: float
    cy: float
    side: float  # 1.0: as wide as a tile
    angle: float = 0.0  # radians, turning the window clockwise on the map (y is down)
    mirror: bool = False  # the image is the mirror image of the map, left to right, before it is turned

    def to_map(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        """(A, t) with map = A @ (u, v) + t for the point (u, v) of the size x size image, pixel centres at (i + .5, j + .5)."""
        cos, sin = math.cos(self.angle), math.sin(self.angle)
        rotation = np.array([[cos, -sin], [sin, cos]])
        if self.mirror:
            rotation = rotation @ np.diag([-1.0, 1.0])
        linear = rotation * (self.side / size)
        return linear, np.array([self.cx, self.cy]) - self.side * rotation @ np.array([0.5, 0.5])

    def tiles(self) -> list[TileXY]:
        """The tiles that the window touches (the ones its bounding box covers)."""
        extent = self.side * (abs(math.cos(self.angle)) + abs(math.sin(self.angle))) / 2  # from the centre to the sides of the bounding box
        half = extent - 1e-9  # a window that only touches a tile does not see it
        x0, x1 = math.floor(self.cx - half), math.floor(self.cx + half)
        y0, y1 = math.floor(self.cy - half), math.floor(self.cy + half)
        return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


@dataclass(frozen=True)
class Ranges:
    """How far a window may differ from the tile it is made for."""

    shift: float = 0.25  # tiles, in x and in y
    min_side: float = 0.84  # tiles; a window smaller than a tile is a crop (0.84 is the side of a crop of 70% of the area)
    max_side: float = 1.5  # tiles; a window larger than a tile zooms out
    max_angle: float = 180.0  # degrees, either way: 180 turns a window all the way round
    mirror: float = 0.5  # the share of the windows that are mirrored

    @property
    def is_identity(self) -> bool:
        return self.shift == 0 and self.min_side == self.max_side == 1.0 and self.max_angle == 0 and self.mirror == 0

    @property
    def reach(self) -> int:
        """How many tiles from the tile a window made for it can see."""
        turn = math.radians(self.max_angle)
        corner = math.sqrt(2) if self.max_angle >= 45 else math.cos(turn) + math.sin(turn)  # a square's half extent is side * corner / 2
        return math.ceil(self.max_side * corner / 2 + self.shift)

    def draw(self, rng: np.random.Generator, tile: TileXY) -> Window:
        """A window around `tile`: the side is drawn evenly in its logarithm, so zooming in and out are alike."""
        side = math.exp(rng.uniform(math.log(self.min_side), math.log(self.max_side)))
        dx, dy = rng.uniform(-self.shift, self.shift, 2)
        angle = math.radians(rng.uniform(-self.max_angle, self.max_angle))
        return Window(tile[0] + 0.5 + dx, tile[1] + 0.5 + dy, side, angle, bool(rng.random() < self.mirror))


def tile_window(tile: TileXY) -> Window:
    """The window that is exactly the tile."""
    return Window(tile[0] + 0.5, tile[1] + 0.5, 1.0)


def lonlat_to_map(coords: np.ndarray) -> np.ndarray:
    """(N, 2) lon/lat in degrees -> (N, 2) map coordinates in tile units at zoom Z (web mercator)."""
    lon, lat = coords[:, 0], np.radians(coords[:, 1])
    return np.stack([(lon + 180) / 360 * 2**Z, (1 - np.arcsinh(np.tan(lat)) / np.pi) / 2 * 2**Z], 1)


def map_to_pixels(window: Window, size: int) -> Callable[[np.ndarray], np.ndarray]:
    """The function that takes (N, 2) map coordinates to pixels of the window's image."""
    linear, offset = window.to_map(size)
    (a, b), (c, d) = np.linalg.inv(linear)

    def to_window(points: np.ndarray) -> np.ndarray:
        # Not `(points - offset) @ inverse.T`: a matrix product can round two equal rows differently, depending on where they
        # are in the array, and then the first and the last point of a ring are no longer the same point.
        x, y = points[:, 0] - offset[0], points[:, 1] - offset[1]
        return np.stack([a * x + b * y, c * x + d * y], 1)

    return to_window


def to_pixels(geometry: BaseGeometry, window: Window, size: int) -> BaseGeometry:
    """A geometry in lon/lat in the pixels of the window's image."""
    to_window = map_to_pixels(window, size)
    return shapely.transform(geometry, lambda coords: to_window(lonlat_to_map(coords)))


def seen_pixels(window: Window, present: Collection[TileXY], size: int) -> np.ndarray:
    """(size, size) bool: the pixels of the window's image that fall on one of the `present` tiles."""
    needed = window.tiles()
    x0, y0 = min(x for x, _ in needed), min(y for _, y in needed)
    grid = np.zeros((max(y for _, y in needed) - y0 + 1, max(x for x, _ in needed) - x0 + 1), np.uint8)
    for x, y in needed:
        if (x, y) in present:
            grid[y - y0, x - x0] = 1
    linear, offset = window.to_map(size)
    matrix = _to_canvas(linear, offset, (x0, y0), 1)
    return cv2.warpAffine(grid, matrix, (size, size), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0).astype(bool)


def _to_canvas(linear: np.ndarray, offset: np.ndarray, origin: tuple[int, int], per_tile: int) -> np.ndarray:
    """The 2 x 3 matrix for cv2.warpAffine(..., WARP_INVERSE_MAP) that takes output pixel (i, j) to the canvas whose pixel
    (0, 0) is the corner of tile `origin` and which has `per_tile` pixels per tile. OpenCV puts pixel centres at integers."""
    linear_canvas = per_tile * linear
    shift = per_tile * (linear @ np.array([0.5, 0.5]) + offset - np.array(origin)) - 0.5
    return np.concatenate([linear_canvas, shift[:, None]], 1)


def draw_window(rng: np.random.Generator, ranges: Ranges, tile: TileXY, present: Collection[TileXY], size: int) -> Window:
    """A window around `tile` that sees at least MIN_VALID of its image, or the tile itself after TRIES draws."""
    if ranges.is_identity:
        return tile_window(tile)
    for _ in range(TRIES):
        window = ranges.draw(rng, tile)
        if seen_pixels(window, present, size).mean() >= MIN_VALID:
            return window
    return tile_window(tile)


def render_image(window: Window, images: Mapping[TileXY, np.ndarray], size: int, per_tile: int) -> np.ndarray:
    """What the window sees: (size, size, 3) uint8, black where there is no tile.

    `images` has the tiles that exist, each (per_tile, per_tile, 3). The tiles are put side by side on a canvas, and the
    window's image is sampled from it with a bilinear interpolation, in one step, so that nothing is resampled twice.
    """
    needed = window.tiles()
    x0, y0 = min(x for x, _ in needed), min(y for _, y in needed)
    canvas = np.zeros(((max(y for _, y in needed) - y0 + 1) * per_tile, (max(x for x, _ in needed) - x0 + 1) * per_tile, 3), np.uint8)
    for (x, y), image in images.items():
        if (x, y) in needed:
            canvas[(y - y0) * per_tile : (y - y0 + 1) * per_tile, (x - x0) * per_tile : (x - x0 + 1) * per_tile] = image
    linear, offset = window.to_map(size)
    matrix = _to_canvas(linear, offset, (x0, y0), per_tile)
    return cv2.warpAffine(canvas, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0))


def join_pieces(pieces: Iterable[tuple[Hashable, BaseGeometry]]) -> list[BaseGeometry]:
    """The buildings from the pieces the tiles hold, (identity, geometry in lon/lat): the pieces of a building that the tile
    borders cut are put together again, the pieces with the same identity."""
    by_identity: dict[Hashable, list[BaseGeometry]] = {}
    for identity, geometry in pieces:
        by_identity.setdefault(identity, []).append(geometry)
    return [parts[0] if len(parts) == 1 else shapely.union_all(parts) for parts in by_identity.values()]


def label_geometries(labels: Sequence[Label] | None, tile: TileXY) -> list[tuple[Hashable, BaseGeometry]]:
    """The `labels` of a tile (rows with osm_id and WKB geometry) as (identity, geometry).

    The identity of a building is its OSM id, the same on every tile that holds a piece of it. A label without one, or with a
    drawn one (the golden-set editor numbers them 0, -1, ... within a tile), is a building of this tile alone.
    """
    return [
        (label["osm_id"] if (label.get("osm_id") or 0) > 0 else (tile, i), wkb.loads(label["geometry"]))
        for i, label in enumerate(labels or [])
    ]


def seen_region(window: Window, present: Collection[TileXY], size: int) -> BaseGeometry:
    """The part of the window's image that is on a tile, as a polygon in pixels. Its edge is where the labels end."""
    to_window = map_to_pixels(window, size)
    region = shapely.union_all([box(x, y, x + 1, y + 1) for x, y in window.tiles() if (x, y) in present])
    return shapely.transform(region, to_window)
