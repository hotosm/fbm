"""Turn single labels to the angle of the building they are the label of.

A label that sits on its building but is turned a few degrees off it (a roof drawn as an axis-aligned box, or traced from an angle) is not a shift, the label
only has to be turned. `best_rotation` turns a label about its centre by every angle of up to `REACH` degrees, with the shifts of up to `NUDGE` px that a turn
needs to stay on the building, and keeps the turn and the nudge with the best IoU. The gain is counted against the best the label reaches at no turn with the
same nudges, so that a label that only has to move does not count as turned. `rotations` finds, in a tile, the labels that gain at least `MIN_GAIN` by a turn of
at least `MIN_ANGLE` degrees, for the building (that at least `AGREE` models draw alike) that each overlaps most when it overlaps it by `MIN_NOW` or more.
`rotate_buildings` turns the whole building (the pieces that the tile borders cut it into, joined by `osm_id`) and cuts it to the tiles again.
"""

# pyright: basic
from collections.abc import Sequence
from dataclasses import dataclass

import shapely
import shapely.affinity
from shapely.geometry.base import BaseGeometry

from .common import A_MIN, Shape, iou
from .shift import consensus

REACH = 30  # degrees that a label is turned by, either way
STEP = 2  # degrees between the turns tried
NUDGE = (-2, -1, 0, 1, 2)  # px that the turned label is moved by in each direction
MIN_ANGLE = 4.0  # degrees: a smaller turn is not worth a change
MIN_GAIN = 0.1  # IoU that the turn gains over the best at no turn
MIN_NOW = 0.3  # IoU of the label with its building before: below it the label is misplaced, not turned
MAX_NOW = 0.85  # and above it the label is right
MODELS = 3  # models that draw the building


@dataclass(frozen=True)
class Turn:
    label: int  # index in the tile's labels
    angle: float  # degrees, counter-clockwise in a picture with y down: `shapely.affinity.rotate` as it is
    dx: float  # px east that the turned label is nudged by
    dy: float  # px south
    iou: float  # of the turned and nudged label with its building
    iou_flat: float  # the best at no turn, with the same nudges
    iou_now: float  # as it is now
    models: int


def turned(label: BaseGeometry, angle: float, dx: float, dy: float) -> BaseGeometry:
    return shapely.affinity.translate(shapely.affinity.rotate(label, angle, origin="centroid"), dx, dy)


def best_rotation(label: BaseGeometry, building: BaseGeometry) -> tuple[float, float, float, float, float]:
    """(angle, dx, dy, iou, iou at no turn): the turn and the nudge that fit the building best, and the best that the nudges reach without a turn."""
    flat = max(iou(shapely.affinity.translate(label, dx, dy), building) for dx in NUDGE for dy in NUDGE)
    best = (0.0, 0.0, 0.0, flat)
    for angle in range(-REACH, REACH + 1, STEP):
        if angle == 0:
            continue
        rotated = shapely.affinity.rotate(label, angle, origin="centroid")
        for dx in NUDGE:
            for dy in NUDGE:
                score = iou(shapely.affinity.translate(rotated, dx, dy), building)
                if score > best[3]:
                    best = (float(angle), float(dx), float(dy), score)
    return best[0], best[1], best[2], best[3], flat


def rotations(labels: Sequence[Shape], models: Sequence[Sequence[Shape]]) -> list[Turn]:
    """The labels of a tile that a turn fits to their building better, each with the turn that fits it best."""
    buildings = [(b, c) for b, c in consensus(models) if c >= MODELS and b.area >= A_MIN]
    out: list[Turn] = []
    for i, label in enumerate(labels):
        if label.clipped or label.area < A_MIN:
            continue
        scored = [(iou(label.geometry, b.geometry), b, c) for b, c in buildings if label.geometry.intersects(b.geometry)]
        if not scored:
            continue
        now, building, count = max(scored, key=lambda t: t[0])
        if not MIN_NOW <= now < MAX_NOW:
            continue
        angle, dx, dy, best, flat = best_rotation(label.geometry, building.geometry)
        if abs(angle) >= MIN_ANGLE and best - flat >= MIN_GAIN:
            out.append(Turn(i, angle, dx, dy, best, flat, now, count))
    return out
