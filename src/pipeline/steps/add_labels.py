"""Add the labels that buildings are missing: a perfect circle for a hut, a square for a building.

A building that the models draw (at least `MODELS` of them, `shift.consensus`) and that no label covers is missing its label.
Two shapes are fitted to it, each with the parameters that describe it and nothing more:
  circle   a centre and a radius
  square   a centre, a side and an angle (equal sides, all corners 90 degrees)
Each is first set from the building's area and centre (and the direction of its longest side, for the square) and then moved, grown and
turned over a small grid to the best IoU with the building. The better of the two is the label if its IoU is at least `MIN_IOU`; a building
that neither fits well is left without one. A place where a label that this step made was removed by hand (`rejected`) gets none again. A building that is longer than wide (`ELONGATED`) is a roof, not a hut, and only gets the square. A building that touches the tile border is skipped, since only part of it is in the tile.
"""

# pyright: basic
import math
from collections.abc import Sequence
from dataclasses import dataclass

import shapely
import shapely.affinity
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from .common import A_MIN, Shape, iou
from .shift import best_move, consensus

MODELS = 3  # models that draw a building for it to be one
SQUARE_ASPECT = 1.25  # the length of a building over its width at which it is no square (`missing_squares`)
SQUARE_FILL = 0.85  # the share of a building that is in the smallest rectangle round it, below which its outline is not clear
SQUARE_IOU = 0.8  # of the fitted square with the building
REPLACE_COVER = 0.2  # share of the building that a label covers for it to be the building's label (`replacements`)
REPLACE_AREA = (
    0.3,
    3.0,
)  # the area of the label over that of the building: a label of several buildings, or a sliver of one, is not this building's label
REPLACE_OTHERS = 0.2  # share of the label that other buildings may cover
REPLACE_NOW = 0.5  # IoU of the label with its building below which the label is bad
REPLACE_GAIN = 0.25  # IoU that the square must gain over the label
REPLACE_SHIFT = 0.75  # fit that moving the label would reach: a label that a shift puts right is not replaced
LABELLED = 0.2  # share of the building that a label may cover before the building has one
EDGE = 1.0  # px: a building this near the tile border is a part of one
CENTRE = (-2, -1, 0, 1, 2)  # px that the centre is tried at, in each direction
SIDE = (0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)  # of the side that has the building's area
TURN = (-10, -6, -3, 0, 3, 6, 10)  # degrees from the direction of the building's longest side


@dataclass(frozen=True)
class Fit:
    shape: str  # circle or square
    geometry: BaseGeometry  # px of the tile
    iou: float
    size: float  # the radius of a circle, the side of a square
    x: float  # the centre
    y: float
    angle: float  # of a square, degrees


def square(x: float, y: float, side: float, angle: float) -> BaseGeometry:
    half = side / 2
    return shapely.affinity.translate(shapely.affinity.rotate(box(-half, -half, half, half), angle, origin=(0, 0)), x, y)


def longest_side(building: BaseGeometry) -> tuple[float, float]:
    """(the angle in degrees of the longest side of the smallest rectangle round the building, that side over the other)."""
    rectangle = shapely.minimum_rotated_rectangle(building)
    if not isinstance(rectangle, Polygon):
        return 0.0, 1.0
    corners = list(rectangle.exterior.coords)
    edges = [(corners[i], corners[i + 1]) for i in range(2)]
    length = [math.hypot(e[1][0] - e[0][0], e[1][1] - e[0][1]) for e in edges]
    (x0, y0), (x1, y1) = edges[0] if length[0] >= length[1] else edges[1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0)), max(length) / max(min(length), 1e-9)


def fit_square(building: BaseGeometry) -> Fit:
    c, s0, a0 = building.centroid, math.sqrt(building.area), longest_side(building)[0]
    best = Fit("square", square(c.x, c.y, s0, a0), -1.0, s0, c.x, c.y, a0)
    for turn in TURN:
        for k in SIDE:
            for dx in CENTRE:
                for dy in CENTRE:
                    shape = square(c.x + dx, c.y + dy, s0 * k, a0 + turn)
                    score = iou(shape, building)
                    if score > best.iou:
                        best = Fit("square", shape, score, s0 * k, c.x + dx, c.y + dy, a0 + turn)
    return best


def missing_squares(
    labels: Sequence[Shape], models: Sequence[Sequence[Shape]], rejected: Sequence[BaseGeometry] = ()
) -> list[tuple[Fit, int]]:
    """The squares to add for the buildings that are square and have no label: a building that at least `MODELS` models draw, that no label covers and that
    is no nearer a tile border than `EDGE`, whose smallest rectangle is no longer than `SQUARE_ASPECT` times its width and has `SQUARE_FILL` of it, and where the
    fitted square has an IoU of `SQUARE_IOU` or more. Simple on purpose: no circles, no long roofs, nothing cut by a tile border."""
    out: list[tuple[Fit, int]] = []
    for building, count in consensus(models):
        g = building.geometry
        minx, miny, maxx, maxy = g.bounds
        if count < MODELS or g.area < A_MIN or min(minx, miny, 256 - maxx, 256 - maxy) <= EDGE:
            continue
        if any(g.intersection(label.geometry).area / g.area >= LABELLED for label in labels) or any(
            g.intersection(r).area / g.area >= LABELLED for r in rejected
        ):
            continue
        rectangle = shapely.minimum_rotated_rectangle(g)
        if (
            not isinstance(rectangle, Polygon)
            or rectangle.area == 0
            or g.area / rectangle.area < SQUARE_FILL
            or longest_side(g)[1] > SQUARE_ASPECT
        ):
            continue
        fit = fit_square(g)
        if fit.iou >= SQUARE_IOU:
            out.append((fit, count))
    return out


def replacements(labels: Sequence[Shape], models: Sequence[Sequence[Shape]]) -> list[tuple[Shape, Fit, int, float]]:
    """The labels to replace by a square: (the label, the square, how many models draw the building, the IoU of the label with the building).

    A building that `missing_squares` would take (at least `MODELS` models, square, away from the tile border, a fitted square of IoU `SQUARE_IOU`) and that
    one label alone covers by `REPLACE_COVER`, when that label overlaps it by IoU less than `REPLACE_NOW` (too big, too small, or crooked), the square gains
    `REPLACE_GAIN` over it, whose area is within `REPLACE_AREA` of the building's and that does not cover other buildings by more than `REPLACE_OTHERS`, no shift of the label would fit it by `REPLACE_SHIFT`, and the square does not sit on other labels. A label that the border cuts is left."""
    out: list[tuple[Shape, Fit, int, float]] = []
    buildings = consensus(models)
    for building, count in buildings:
        g = building.geometry
        minx, miny, maxx, maxy = g.bounds
        if count < MODELS or g.area < A_MIN or min(minx, miny, 256 - maxx, 256 - maxy) <= EDGE:
            continue
        covering = [label for label in labels if g.intersection(label.geometry).area / g.area >= REPLACE_COVER]
        if len(covering) != 1 or covering[0].clipped:
            continue
        label = covering[0]
        if not REPLACE_AREA[0] <= label.area / g.area <= REPLACE_AREA[1]:
            continue
        if sum(label.geometry.intersection(o.geometry).area for o, _ in buildings if o is not building) / label.area > REPLACE_OTHERS:
            continue  # the label is of several buildings
        rectangle = shapely.minimum_rotated_rectangle(g)
        if (
            not isinstance(rectangle, Polygon)
            or rectangle.area == 0
            or g.area / rectangle.area < SQUARE_FILL
            or longest_side(g)[1] > SQUARE_ASPECT
        ):
            continue
        now = iou(label.geometry, g)
        if now >= REPLACE_NOW or best_move(label.geometry, g)[2] >= REPLACE_SHIFT:
            continue
        fit = fit_square(g)
        if fit.iou < SQUARE_IOU or fit.iou - now < REPLACE_GAIN:
            continue
        if any(
            other is not label and fit.geometry.intersection(other.geometry).area / fit.geometry.area > LABELLED / 4 for other in labels
        ):
            continue
        out.append((label, fit, count, now))
    return out
