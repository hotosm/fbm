from shapely.geometry import Point, box

from pipeline.steps.common import AuditTile, Shape
from pipeline.steps.shift import CONTAINED, SUGGEST_OVERLAP, best_move, consensus, detect, fit, overlap


def hut(x: float, y: float, r: float = 9.0) -> Shape:
    return Shape(Point(x, y).buffer(r))


def models(*huts: Shape) -> list[list[Shape]]:
    return [list(huts) for _ in range(4)]


def test_buildings_that_models_draw_alike_are_one_building() -> None:
    [(building, count)] = consensus(models(hut(60, 60)))
    assert count == 4 and building.geometry.centroid.distance(Point(60, 60)) < 1
    assert consensus([[hut(60, 60)], [hut(200, 200)], [], []]) == []  # no two models agree on either


def test_a_label_is_moved_to_where_it_fits_its_building() -> None:
    dx, dy, best = best_move(Point(50, 50).buffer(9), Point(56, 52).buffer(9))
    assert abs(dx - 6) <= 1 and abs(dy - 2) <= 1 and best > 0.9


def test_fit_is_the_iou_and_a_label_inside_a_larger_building_has_a_fixed_fit() -> None:
    assert fit(box(0, 0, 10, 10), box(0, 0, 10, 10)) == 1.0 and fit(box(0, 0, 10, 10), box(50, 50, 60, 60)) == 0.0
    assert fit(box(10, 10, 20, 20), box(0, 0, 40, 40)) == CONTAINED  # a hut drawn smaller than its roof is not misplaced


def test_overlap_is_the_share_of_a_label_that_others_cover() -> None:
    label = box(0, 0, 10, 10)
    assert overlap(label, []) == 0.0 and overlap(label, [box(20, 20, 30, 30)]) == 0.0
    assert overlap(label, [box(5, 0, 15, 10)]) == 0.5 and overlap(label, [box(0, 0, 10, 10), box(5, 5, 9, 9)]) == 1.0
    assert 0 < SUGGEST_OVERLAP < 1  # a shift is never suggested onto labels


def tile(labels: list[tuple[int, int, int, int]], buildings: list[tuple[int, int, int, int]]) -> AuditTile:
    """A tile whose labels are boxes, and that four models draw the buildings of."""
    return AuditTile((1, 2, 3), [Shape(box(*b)) for b in labels], [[Shape(box(*b)) for b in buildings] for _ in range(4)])


def test_a_label_wanted_on_free_ground_is_a_shift() -> None:
    labels = [(40, 40, 70, 70), (150, 40, 180, 70), (40, 150, 70, 180), (150, 150, 180, 180)]
    buildings = [(40, 40, 70, 70), (150, 40, 180, 70), (40, 150, 70, 180), (156, 153, 186, 183)]  # the last label is 6 px left and 3 up
    (issue,) = detect(tile(labels, buildings))
    assert abs(issue.detail["dx"] - 6) <= 1 and abs(issue.detail["dy"] - 3) <= 1 and issue.detail["taken"] == 0 and issue.confidence > 0.2


def test_a_label_wanted_where_another_label_is_is_not() -> None:
    labels = [(40, 40, 70, 70), (82, 40, 112, 70), (40, 150, 70, 180), (150, 150, 180, 180)]  # a row of alike houses, 42 px apart
    buildings = [(40, 40, 70, 70), (82, 40, 112, 70), (40, 150, 70, 180), (150, 150, 180, 180), (124, 40, 154, 70)]
    assert all(issue.confidence < 0.1 for issue in detect(tile(labels, buildings)) if issue.detail["taken"] > 0.3)
