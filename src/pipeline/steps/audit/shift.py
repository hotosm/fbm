"""Shift: one building's label is in the wrong place, while the labels around it are not.

A label is moved over the buildings of a model by every shift of up to `REACH` px, and the IoU with the building it overlaps best
is kept (cv2's cross-correlation does all the shifts at once). The shift that fits each model best is the label's own; the tile has
a shift of its own, the median of its well-matched labels', which is a shift of the whole tile (or project) and not of this label. A label
is shifted when the models' shift differs from the tile's by `MIN_PX` and moving it by the difference raises the IoU.

The confidence grows with the IoU that the shift gains, with how many of the models agree on it within 2 px, with the size of the label and with how smoothly the
IoU falls with the distance from the best shift (a real offset is a hill, a coincidence a spike); it is lower at the tile border.
The area is the label.

    uv run python scripts/shift.py --dataset build/v1.1 --project 18516
"""

from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry.base import BaseGeometry

from .common import AuditTile, Issue, Shape, border_factor, clamp, raster, size_factor

REACH = 12  # px a label may move in each direction
MIN_PX = 2.0  # px that the label's shift must differ from the tile's
MIN_GAIN = 0.1  # IoU that moving the label must gain
MIN_AREA = 100.0  # a smaller label is moved by the noise of the models' outlines as much as by a real offset


@dataclass(frozen=True)
class Alignment:
    surface: np.ndarray  # IoU with the best-overlapping building for the label moved by (dy, dx), at [dy + REACH, dx + REACH]
    dy: int
    dx: int
    iou: float  # at the best shift
    iou0: float  # at no shift
    building: int  # index of the building it fits best at the best shift


def align(label: BaseGeometry, buildings: list[Shape]) -> Alignment | None:
    """How the label fits the buildings of one model at every shift; None when no building is within reach."""
    minx, miny, maxx, maxy = label.bounds
    x0, y0 = int(np.floor(minx)), int(np.floor(miny))
    width, height = int(np.ceil(maxx)) - x0 + 1, int(np.ceil(maxy)) - y0 + 1
    template = raster(label, x0, y0, width, height)
    area = float(template.sum())
    if area == 0:
        return None
    window = (x0 - REACH, y0 - REACH, x0 + width + REACH, y0 + height + REACH)
    surface = np.zeros((2 * REACH + 1, 2 * REACH + 1), np.float32)
    best_building, best = -1, 0.0
    for k, b in enumerate(buildings):
        bx0, by0, bx1, by1 = b.geometry.bounds
        if bx1 < window[0] or by1 < window[1] or bx0 > window[2] or by0 > window[3]:
            continue
        mask = raster(b.geometry, window[0], window[1], width + 2 * REACH, height + 2 * REACH)
        overlap = cv2.matchTemplate(mask, template, cv2.TM_CCORR)  # [dy + REACH, dx + REACH]: the label moved by (dx, dy)
        inside = bx0 >= window[0] and by0 >= window[1] and bx1 <= window[2] and by1 <= window[3]
        iou = overlap / (area + (float(mask.sum()) if inside else b.area) - overlap)
        better = iou > surface
        surface = np.where(better, iou, surface)
        peak = float(iou.max())
        if peak > best:
            best, best_building = peak, k
    if best_building < 0:
        return None
    dy, dx = np.unravel_index(int(np.argmax(surface)), surface.shape)
    return Alignment(surface, int(dy) - REACH, int(dx) - REACH, float(surface[dy, dx]), float(surface[REACH, REACH]), best_building)


def smoothness(surface: np.ndarray, dy: int, dx: int, rings: int = 6) -> float:
    """The share of the steps outwards from (dy, dx), ring by ring, along which the mean IoU falls: 1 for a hill."""
    yy, xx = np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1]
    distance = np.maximum(np.abs(yy - dy), np.abs(xx - dx))
    means = [float(surface[distance == r].mean()) for r in range(rings + 1) if (distance == r).any()]
    return float(np.mean(np.diff(means) < 0)) if len(means) > 1 else 0.0


def detect(tile: AuditTile) -> list[Issue]:
    labels = [(i, s) for i, s in enumerate(tile.labels) if s.area >= MIN_AREA]
    fits: dict[int, list[Alignment | None]] = {i: [align(s.geometry, model) for model in tile.models] for i, s in labels}
    # the shift of the tile: the median of what every well-fitting label wants, those that want none too, so one label that is off does not set it
    wanted = [(a.dy, a.dx) for found in fits.values() for a in found if a is not None and a.iou >= 0.5]
    tile_shift = (int(np.median([w[0] for w in wanted])), int(np.median([w[1] for w in wanted]))) if len(wanted) >= 3 else (0, 0)
    issues: list[Issue] = []
    for i, label in labels:
        found = [a for a in fits[i] if a is not None and a.iou >= 0.4]
        if not found:
            continue
        dy, dx = int(np.median([a.dy for a in found])), int(np.median([a.dx for a in found]))
        moved = np.hypot(dy - tile_shift[0], dx - tile_shift[1])
        if moved < MIN_PX:
            continue
        agree = sum(max(abs(a.dy - dy), abs(a.dx - dx)) <= 2 for a in found) / len(tile.models)
        surfaces = [a.surface for a in found]
        gain = float(np.mean([s[dy + REACH, dx + REACH] - s[tile_shift[0] + REACH, tile_shift[1] + REACH] for s in surfaces]))
        if gain < MIN_GAIN:
            continue
        smooth = smoothness(np.mean(surfaces, 0), dy, dx)
        far = 1.0 - 0.1 * clamp(moved - 6.0, 0.0, 4.0)  # a label that is wanted far away is more often matched to another building
        confidence = agree * clamp(gain / 0.4) * (0.5 + 0.5 * smooth) * size_factor(label.area, 600.0) * border_factor(label.geometry) * far
        issues.append(
            Issue(
                "shift",
                tile.key,
                label.geometry,
                clamp(confidence),
                {"dx": dx, "dy": dy, "px": float(moved), "gain": gain, "agree": agree, "smooth": smooth},
            )
        )
    return issues
