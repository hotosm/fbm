import numpy as np
from shapely.geometry import box

from pipeline.steps.audit.common import AuditTile, Shape
from pipeline.steps.audit.shift_v2 import REACH, detect, support


def blob(*boxes: tuple[int, int, int, int]) -> np.ndarray:
    out = np.zeros((256, 256), np.float32)
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = 1.0
    return out


def tile(labels: list[tuple[int, int, int, int]], buildings: list[tuple[int, int, int, int]]) -> AuditTile:
    return AuditTile((1, 2, 3), [Shape(box(*b)) for b in labels], [[] for _ in range(4)], None, [blob(*buildings) for _ in range(4)])


def test_support_peaks_at_the_shift_that_puts_the_label_on_the_building() -> None:
    fit = support(box(40, 40, 70, 70), 2 * blob((46, 37, 76, 67)) - 1)  # the building is 6 px right and 3 up of the label
    assert fit is not None
    surface, dy, dx = fit
    assert (dy, dx) == (-3, 6) and surface[dy + REACH, dx + REACH] > 0.99 and surface[REACH, REACH] < 0.6


def test_a_label_wanted_on_free_ground_is_a_shift() -> None:
    labels = [(40, 40, 70, 70), (150, 40, 180, 70), (40, 150, 70, 180), (150, 150, 180, 180)]
    buildings = [(40, 40, 70, 70), (150, 40, 180, 70), (40, 150, 70, 180), (156, 153, 186, 183)]  # the last label is 6 px left and 3 up
    (issue,) = detect(tile(labels, buildings))
    assert (issue.detail["dx"], issue.detail["dy"]) == (6, 3) and issue.detail["taken"] == 0 and issue.confidence > 0.2


def test_a_label_wanted_where_another_label_is_is_not() -> None:
    labels = [(40, 40, 70, 70), (82, 40, 112, 70), (40, 150, 70, 180), (150, 150, 180, 180)]  # a row of alike houses, 42 px apart
    buildings = [(40, 40, 70, 70), (82, 40, 112, 70), (40, 150, 70, 180), (150, 150, 180, 180), (124, 40, 154, 70)]
    shifted = [(i for i in detect(tile(labels, buildings)) if i.detail["taken"] > 0.3)]
    assert all(i.confidence < 0.1 for group in shifted for i in group)
