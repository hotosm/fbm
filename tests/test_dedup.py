import numpy as np
import pytest
from shapely.geometry import box

from pipeline.base import Building, TileMeta
from pipeline.predictions import PredictionSet
from pipeline.steps import dedup as step
from pipeline.tile import tile_bounds

dedup = step.Dedup(PredictionSet())

X, Y = 361313, 199746
META = TileMeta(project_id=1, tile_x=X, tile_y=Y, width=256, height=256)
IMAGE = np.zeros((256, 256, 3), np.uint8)


def frac(fx: tuple[float, float], fy: tuple[float, float]):
    """A box covering fractions fx, fy of the tile, in lon/lat."""
    west, south, east, north = tile_bounds(X, Y)
    w, h = east - west, north - south
    return box(west + fx[0] * w, north - fy[1] * h, west + fx[1] * w, north - fy[0] * h)


@pytest.fixture
def predicted(monkeypatch):
    """The model's buildings, set by the test; the model itself is never run."""
    found: list = []
    monkeypatch.setattr(step.Dedup, "_predicted", lambda self, meta: found)
    return found


def ids(result) -> list[int]:
    return [b.osm_id for b in result.buildings]


def test_without_a_prediction_the_smaller_copy_is_kept(predicted):
    big, small = Building(1, frac((0.1, 0.5), (0.1, 0.5))), Building(2, frac((0.1, 0.48), (0.1, 0.48)))
    result = dedup(IMAGE, [big, small], META)
    assert ids(result) == [2]
    assert result.info == {"removed": [1], "by_model": 0, "by_size": 1}
    assert result.confidence == 0.5


def test_the_copy_closer_to_the_predicted_building_is_kept(predicted):
    predicted.append(frac((0.1, 0.5), (0.1, 0.5)))
    big, small = Building(1, frac((0.1, 0.5), (0.1, 0.5))), Building(2, frac((0.1, 0.46), (0.1, 0.46)))
    result = dedup(IMAGE, [big, small], META)
    assert ids(result) == [1]
    assert result.info["by_model"] == 1


def test_a_small_building_inside_a_large_one_is_not_a_duplicate(predicted):
    hall, shed = Building(1, frac((0.1, 0.6), (0.1, 0.6))), Building(2, frac((0.2, 0.3), (0.2, 0.3)))
    assert ids(dedup(IMAGE, [hall, shed], META)) == [1, 2]


def test_neighbours_that_touch_are_not_duplicates(predicted):
    a, b = Building(1, frac((0.1, 0.3), (0.1, 0.3))), Building(2, frac((0.25, 0.45), (0.1, 0.3)))
    assert ids(dedup(IMAGE, [a, b], META)) == [1, 2]


def test_three_copies_keep_one(predicted):
    copies = [Building(k, frac((0.1, 0.5 - 0.01 * k), (0.1, 0.5 - 0.01 * k))) for k in range(3)]
    result = dedup(IMAGE, copies, META)
    assert ids(result) == [2]
    assert sorted(result.info["removed"]) == [0, 1]


def test_the_model_is_not_run_without_a_duplicate(monkeypatch):
    monkeypatch.setattr(step.Dedup, "_predicted", lambda self, meta: pytest.fail("the model was run"))
    a, b = Building(1, frac((0.1, 0.2), (0.1, 0.2))), Building(2, frac((0.5, 0.6), (0.5, 0.6)))
    assert dedup(IMAGE, [a, b], META).confidence == 1.0
