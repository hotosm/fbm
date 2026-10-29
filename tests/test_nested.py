import numpy as np
from shapely.geometry import Polygon, box

from pipeline.base import Building, StepResult, TileMeta
from pipeline.steps.nested import nested
from pipeline.tile import tile_bounds

X, Y = 361313, 199746
META = TileMeta(project_id=1, tile_x=X, tile_y=Y, width=256, height=256)
IMAGE = np.zeros((256, 256, 3), np.uint8)
WEST, SOUTH, EAST, NORTH = tile_bounds(X, Y)
M_E = 111_320 * np.cos(np.radians((SOUTH + NORTH) / 2))  # metres per degree
M_N = 110_540


def square(east_m: float, north_m: float, side_m: float) -> Polygon:
    """A square of `side_m` with its south-west corner `east_m`, `north_m` from the tile's south-west corner."""
    x, y = WEST + east_m / M_E, SOUTH + north_m / M_N
    return box(x, y, x + side_m / M_E, y + side_m / M_N)


def ids(result: StepResult) -> list[int]:
    return [b.osm_id for b in result.buildings]


def test_a_sliver_inside_a_building_is_removed() -> None:
    hall, sliver = Building(1, square(10, 10, 20)), Building(2, square(15, 15, 1.5))  # 400 m², 2.25 m²
    result = nested(IMAGE, [hall, sliver], META)
    assert ids(result) == [1]
    assert result.info == {"removed": [2]}
    assert result.confidence == 0.5


def test_a_tiny_polygon_inside_a_building_is_removed() -> None:
    house, tiny = Building(1, square(10, 10, 10)), Building(2, square(12, 12, 2.8))  # 100 m², 7.8 m²
    assert ids(nested(IMAGE, [house, tiny], META)) == [1]


def test_a_hut_on_its_own_is_kept() -> None:
    house, hut = Building(1, square(10, 10, 10)), Building(2, square(30, 30, 2.5))
    assert ids(nested(IMAGE, [house, hut], META)) == [1, 2]


def test_a_building_above_the_size_limit_is_kept() -> None:
    hall, annex = Building(1, square(10, 10, 20)), Building(2, square(15, 15, 4))  # 16 m²
    assert ids(nested(IMAGE, [hall, annex], META)) == [1, 2]


def test_a_shed_in_a_courtyard_is_kept() -> None:
    outer, hole = square(10, 10, 30), square(15, 15, 20)
    ring = Polygon(outer.exterior.coords, [hole.exterior.coords])
    block, shed = Building(1, ring), Building(2, square(20, 20, 2.5))
    assert ids(nested(IMAGE, [block, shed], META)) == [1, 2]


def test_a_hut_that_only_touches_a_building_is_kept() -> None:
    house, hut = Building(1, square(10, 10, 10)), Building(2, square(19, 12, 2.5))  # 60% outside
    assert ids(nested(IMAGE, [house, hut], META)) == [1, 2]


def test_copies_of_about_the_same_size_are_left_to_dedup() -> None:
    a, b = Building(1, square(10, 10, 3)), Building(2, square(10, 10, 2.8))
    assert ids(nested(IMAGE, [a, b], META)) == [1, 2]
