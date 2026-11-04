from shapely.geometry import box

from pipeline.steps.building_rotation import best_rotation, rotations, turned
from pipeline.steps.common import Shape


def models(*shapes: Shape) -> list[list[Shape]]:
    return [list(shapes) for _ in range(4)]


def test_a_box_over_a_turned_roof_is_turned_to_it() -> None:
    roof = turned(box(100, 100, 130, 124), 14, 0, 0)
    angle, _, _, best, flat = best_rotation(box(100, 100, 130, 124), roof)
    assert abs(angle - 14) <= 2 and best > 0.9 and best - flat > 0.15


def test_only_a_label_that_gains_by_a_turn_is_found() -> None:
    roof = turned(box(100, 100, 130, 124), 14, 0, 0)
    found = rotations([Shape(box(100, 100, 130, 124))], models(Shape(roof)))
    assert len(found) == 1 and abs(found[0].angle - 14) <= 2 and found[0].iou - found[0].iou_flat >= 0.1
    assert rotations([Shape(roof)], models(Shape(roof))) == []  # it fits already
    assert rotations([Shape(box(10, 10, 30, 30))], models(Shape(roof))) == []  # it is not on this building
