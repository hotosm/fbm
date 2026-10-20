"""z19 slippy-map tile arithmetic."""

import math

Z = 19
SIZE = 256  # px per side of a tile image


def lon(x: float) -> float:
    return x / 2**Z * 360 - 180


def lat(y: float) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2**Z))))


def tile_x(lon_deg: float) -> int:
    return math.floor((lon_deg + 180) / 360 * 2**Z)


def tile_y(lat_deg: float) -> int:
    return math.floor((1 - math.asinh(math.tan(math.radians(lat_deg))) / math.pi) / 2 * 2**Z)


def tile_bounds(x: int, y: int) -> tuple[float, float, float, float]:
    """(west, south, east, north) of tile (x, y) in lon/lat."""
    return lon(x), lat(y + 1), lon(x + 1), lat(y)


def tile_id(x: int, y: int) -> str:
    """The name the source dataset gave a tile. Not unique: projects that overlap share it."""
    return f"OAM-{x}-{y}-{Z}"
