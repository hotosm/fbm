"""z19 slippy-map tile arithmetic."""

import math

Z = 19


def lon(x: float) -> float:
    return x / 2**Z * 360 - 180


def lat(y: float) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2**Z))))


def tile_bounds(x: int, y: int) -> tuple[float, float, float, float]:
    """(west, south, east, north) of tile (x, y) in lon/lat."""
    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def tile_id(x: int, y: int) -> str:
    """The name the source dataset gave a tile. Not unique: projects that overlap share it."""
    return f"OAM-{x}-{y}-{Z}"
