from shapely.geometry import Polygon

from pipeline.base import Building, TileMeta
from pipeline.steps.regular import regular
from pipeline.tile import tile_bounds

X, Y = 361313, 199746
META = TileMeta(project_id=1, tile_x=X, tile_y=Y, width=512, height=512)
WEST, SOUTH, EAST, NORTH = tile_bounds(X, Y)


def lonlat(points: list[tuple[float, float]]) -> Polygon:
    """A polygon given in pixels of the tile, (0, 0) the north-west corner."""
    w, h = (EAST - WEST) / 512, (NORTH - SOUTH) / 512
    return Polygon([(WEST + x * w, NORTH - y * h) for x, y in points])


def test_a_wobbly_rectangle_becomes_a_rectangle_in_the_same_place():
    wobbly = lonlat([(100, 100), (160, 102), (200, 100), (201, 140), (200, 180), (150, 179), (100, 180), (99, 140)])
    result = regular(None, [Building(7, wobbly)], META)
    (b,) = result.buildings
    assert b.osm_id == 7 and b.geometry.is_valid
    assert len(b.geometry.exterior.coords) == 5  # four corners
    assert b.geometry.intersection(wobbly).area / b.geometry.union(wobbly).area > 0.95


def test_overlapping_labels_come_out_apart_and_slivers_are_removed():
    a, b = lonlat([(100, 100), (200, 100), (200, 200), (100, 200)]), lonlat([(180, 100), (280, 100), (280, 200), (180, 200)])
    sliver = lonlat([(400, 0), (401, 0), (401, 0.5), (400, 0.5)])
    result = regular(None, [Building(1, a), Building(2, b), Building(3, sliver)], META)
    assert {x.osm_id for x in result.buildings} == {1, 2} and result.info["removed"] == [3]
    first, second = (x.geometry for x in result.buildings)
    assert first.intersection(second).area < 1e-3 * first.area


def test_no_labels_is_a_no_op():
    assert regular(None, [], META).buildings == []

