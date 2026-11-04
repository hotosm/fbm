"""Types shared by the pipeline and its steps."""

import math
from dataclasses import dataclass

import rasterio
from rasterio.transform import from_bounds
from shapely.geometry.base import BaseGeometry

from pipeline.tile import lat, lon


@dataclass(frozen=True)
class Building:
    """A building as the steps see it: the OSM id and the outline in lon/lat. `layout.to_pieces` cuts them to the tile."""

    osm_id: int
    geometry: BaseGeometry


@dataclass(frozen=True)
class TileMeta:
    """Per-tile context a step may need besides the image and labels (e.g. to map lon/lat to pixels)."""

    project_id: int
    tile_x: int  # z19 tile column
    tile_y: int  # z19 tile row
    width: int
    height: int

    @property
    def key(self) -> tuple[int, int, int]:
        """What identifies a tile: its name repeats across projects, so the project is part of it."""
        return self.project_id, self.tile_x, self.tile_y

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in lon/lat."""
        return lon(self.tile_x), lat(self.tile_y + 1), lon(self.tile_x + 1), lat(self.tile_y)

    @property
    def west(self) -> float:
        return self.bounds[0]

    @property
    def south(self) -> float:
        return self.bounds[1]

    @property
    def east(self) -> float:
        return self.bounds[2]

    @property
    def north(self) -> float:
        return self.bounds[3]

    @property
    def transform(self) -> "rasterio.Affine":
        """Pixel -> lon/lat (CRS84) affine for this tile."""
        return from_bounds(self.west, self.south, self.east, self.north, self.width, self.height)


type Key = tuple[int, int, int]  # project_id, tile_x, tile_y


def metres_per_px(m: TileMeta) -> tuple[float, float]:
    """The ground size of a pixel of the tile, (x, y) in metres."""
    t = m.transform
    lat_deg = (m.south + m.north) / 2
    return t.a * 111_320 * math.cos(math.radians(lat_deg)), -t.e * 110_540
