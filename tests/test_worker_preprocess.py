"""hot_worker.preprocess on made-up buildings of every awkward kind, over a block of tiles with one missing."""

import math

import numpy as np
import shapely
from hot_worker import preprocess
from hot_worker.preprocess import (
    cut_segments,
    join_pieces,
    label_geometries,
    rings_of,
    tile_lat,
    tile_lon,
    window_targets,
)
from hot_worker.windows import Window
from worker_data import TILE, StoredLabel

PX = 64  # the made-up buildings are given in pixels of a 64 px tile
RADIUS, MARGIN = 2.0, 1.0


def lonlat(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points in pixels of the 64 px tiles from TILE on (they may reach into the next tiles), in lon/lat."""
    return [(tile_lon(TILE[0] + x / PX), tile_lat(TILE[1] + y / PX)) for x, y in points]


def turned(cx: float, cy: float, width: float, height: float, degrees: float) -> list[tuple[float, float]]:
    angle = math.radians(degrees)
    corners = [(-width / 2, -height / 2), (width / 2, -height / 2), (width / 2, height / 2), (-width / 2, height / 2)]
    return [(cx + x * math.cos(angle) - y * math.sin(angle), cy + x * math.sin(angle) + y * math.cos(angle)) for x, y in corners]


def buildings() -> list[shapely.Polygon | shapely.MultiPolygon]:
    """Buildings over a 3 x 3 block of tiles, in lon/lat: turned, concave, tiny, overlapping, with a hole, in two parts, and
    across the tile borders."""
    shapes = [
        shapely.Polygon(lonlat(turned(30, 30, 24, 12, 17))),
        shapely.Polygon(lonlat(turned(96, 40, 40, 9, -61))),  # across the border of the first and the second tile
        shapely.Polygon(lonlat([(70, 70), (110, 70), (110, 80), (80, 80), (80, 110), (70, 110)])),  # an L
        shapely.Polygon(lonlat([(130, 20), (170, 20), (170, 50), (160, 50), (160, 30), (140, 30), (140, 50), (130, 50)])),  # a U
        shapely.Polygon(lonlat([(20, 100), (20.6, 100), (20.6, 100.5), (20, 100.5)])),  # smaller than a pixel
        shapely.Polygon(lonlat([(40, 140), (41.4, 140), (41.4, 141.2), (40, 141.2)])),  # a pixel or two
        shapely.Polygon(lonlat(turned(100, 150, 30, 30, 0))),
        shapely.Polygon(lonlat(turned(112, 160, 14, 14, 30))),  # on the corner of the one before
        shapely.Polygon(lonlat(turned(160, 150, 36, 36, 8)), [lonlat(turned(160, 150, 12, 12, 8))]),  # a courtyard, to be filled
        shapely.MultiPolygon([shapely.Polygon(lonlat(turned(10, 170, 8, 8, 0))), shapely.Polygon(lonlat(turned(30, 180, 10, 6, 45)))]),
        shapely.Polygon(lonlat(turned(128, 96, 50, 20, 33))),  # over the corner of four tiles
        shapely.Polygon(lonlat(turned(120, 118, 30, 8, 0))),  # into the tile that is missing
    ]
    return shapes


MISSING = (TILE[0] + 2, TILE[1] + 1)


def tile_labels() -> dict[tuple[int, int], list[StoredLabel]]:
    """The labels of each tile of the block but MISSING: the pieces of the buildings it holds, as the dataset cuts them."""
    labels: dict[tuple[int, int], list[StoredLabel]] = {}
    for x in range(TILE[0], TILE[0] + 3):
        for y in range(TILE[1], TILE[1] + 3):
            if (x, y) == MISSING:
                continue
            square = shapely.box(tile_lon(x), tile_lat(y + 1), tile_lon(x + 1), tile_lat(y))
            labels[(x, y)] = [
                {"osm_id": i + 1, "geometry": shapely.to_wkb(piece), "is_clipped": True}
                for i, building in enumerate(buildings())
                if not (piece := shapely.intersection(building, square)).is_empty and piece.area > 0
            ]
    return labels


def test_the_pieces_of_a_building_join_into_one_and_its_hole_is_filled() -> None:
    labels = tile_labels()
    pieces = [piece for tile, tile_labels in labels.items() for piece in label_geometries(tile_labels, tile)]
    joined = join_pieces(pieces)
    assert len(joined) == len(buildings())
    courtyard = rings_of(preprocess.filled_polygons([buildings()[8]]))
    assert len(courtyard.offsets) == 2  # one ring: the hole is gone


def test_a_window_over_a_missing_tile_cuts_the_buildings_at_its_edge() -> None:
    labels = tile_labels()
    window = Window(MISSING[0], MISSING[1] + 0.5, 1.0)  # half over the tile before the missing one, half over it
    seen = {tile: labels[tile] for tile in window.tiles() if tile in labels}
    maps = window_targets(window, seen, 64, RADIUS, MARGIN)
    cut = cut_segments(window, seen.keys(), 64)
    assert any(np.allclose(segment[[0, 2]], 32) for segment in cut[4:])  # the edge of the missing tile, down the middle
    # the building that reaches into the missing tile has no outline where it is cut, in the middle of the image
    row = 118 - PX  # its middle; the window shows the tiles at 64 px, from the top of the row of tiles that has the missing one
    assert maps[0, row, 28:32].min() == 255 and maps[1, row, 31] == 0
