from shapely.geometry import Point, box

from pipeline.steps.add_labels import (
    fit_square,
    replacements,
    square,
)
from pipeline.steps.common import Shape


def models(*shapes: Shape) -> list[list[Shape]]:
    return [list(shapes) for _ in range(4)]




def test_a_square_is_fitted_with_a_centre_a_side_and_an_angle() -> None:
    fit = fit_square(square(120, 80, 22, 30))
    assert fit.iou > 0.97 and abs(fit.size - 22) < 1 and round(fit.angle) % 90 == 30










def test_only_a_clearly_square_building_without_a_label_gets_a_square() -> None:
    from pipeline.steps.add_labels import missing_squares

    [(fit, _)] = missing_squares([], models(Shape(square(120, 120, 24, 15))))
    assert fit.shape == "square" and fit.iou > 0.95 and abs(fit.size - 24) < 1.5
    assert missing_squares([], models(Shape(Point(120, 120).buffer(12)))) == []  # a hut is not a square
    assert missing_squares([], models(Shape(box(100, 100, 140, 120)))) == []  # nor is a long roof: 40 by 20
    assert missing_squares([Shape(box(105, 105, 135, 135))], models(Shape(square(120, 120, 24, 15)))) == []  # it has a label


def test_a_label_that_is_far_from_its_square_building_is_replaced_by_a_square() -> None:
    roof = Shape(square(120, 120, 24, 15))
    too_big = Shape(square(120, 120, 36, 15))  # covers the building but is not its shape
    found = replacements([too_big], models(roof))
    assert len(found) == 1 and found[0][0] is too_big and found[0][1].iou > 0.9 and found[0][3] < 0.5


def test_a_label_that_fits_or_that_a_shift_would_fix_is_not_replaced() -> None:
    roof = Shape(square(120, 120, 24, 15))
    assert replacements([Shape(square(120, 120, 25, 15))], models(roof)) == []  # fits
    assert replacements([Shape(square(128, 120, 24, 15))], models(roof)) == []  # a shift puts it right
    assert replacements([], models(roof)) == []  # nothing to replace


def test_a_label_of_several_buildings_or_a_sliver_is_not_replaced() -> None:
    roof = Shape(square(120, 120, 24, 15))
    row = Shape(box(40, 100, 200, 140))  # a row of buildings: far bigger than the one
    assert replacements([row], models(roof)) == []
    assert replacements([Shape(box(110, 112, 130, 118))], models(roof)) == []  # a sliver of it
