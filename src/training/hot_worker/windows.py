"""Windows on the map: a view of the dataset that is shifted, zoomed out or rotated against the tile it is made for.

A tile is one z19 map tile. A window is a square on the map, in units of tiles (x right, y down), given by its centre, its
side and its angle. The training image is what the window sees, rendered at S x S pixels from the tiles under it, and its
targets are made from the labels of those tiles. Where there is no tile, the window sees nothing: those pixels are not seen,
the image is black there and the loss leaves them out.

The tiles under a window are the tiles of the same project in the same split that the dataset has. Other tiles of the project
are not there to look at (they have no labels, and a tile of another split must not leak into training). Making the image,
the targets and the mask of a window is the work of `preprocess`.
"""

import math
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .preprocess import TileXY, seen_pixels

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

    def to_map(self, size: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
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


def draw_window(rng: np.random.Generator, ranges: Ranges, tile: TileXY, present: Collection[TileXY], size: int) -> Window:
    """A window around `tile` that sees at least MIN_VALID of its image, or the tile itself after TRIES draws."""
    if ranges.is_identity:
        return tile_window(tile)
    for _ in range(TRIES):
        window = ranges.draw(rng, tile)
        if seen_pixels(window, present, size).mean() >= MIN_VALID:
            return window
    return tile_window(tile)
