"""A label that sits a few pixels off its building, while the labels around it do not.

The buildings of the models are the consensus of all of them (`consensus`: shapes that at least `AGREE` models draw alike are one building). `fit` says how well
a label is a building's, `best_move` where to move it, `overlap` how much of it other labels cover.

`detect` finds the labels that the models want elsewhere. A label is moved over the models' buildings by every shift of up to `REACH` px (`align`; cv2's
cross-correlation does all the shifts at once), and the shift that fits best is what the models want for it. The shift of the tile is the median of what its
well-fitting labels want, so that a shift of the whole tile (or project) is not a label's own.

What the reviews found: a label that fits a building very well after the shift is often just a label of one house matched to the next one, so the fit alone says
nothing. What separates the two is where the label is wanted: a real offset moves the label to free ground (`taken` is the share of the moved label that another
label already covers, a false match lands on the neighbour's label), and not further than the label is wide (`relative`). The confidence is the gain in fit, how
many models agree, and those two, so a shift is believed when it moves a label to a free place by a fraction of its width.
"""

# pyright: basic
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry.base import BaseGeometry

from .common import A_MIN, AuditTile, Issue, Shape, border_factor, clamp, iou, raster, size_factor, union

SAME = 0.5  # IoU at which two models' buildings are one building
AGREE = 2  # models that draw a building for it to count
CONTAINED = 0.85  # fit of a label that lies wholly inside a larger building: a hut drawn smaller than it is, which is not misplaced
REFINE = 3  # px that a moved label is tried around the meeting of the centres
SUGGEST_OVERLAP = 0.05  # share of a label that other labels may cover where a suggestion puts it: a shift never moves a label onto a building that has a label

REACH = 24  # px a label may move in each direction
MIN_PX = 2.0  # px that the label's shift must differ from the tile's
MIN_AREA = 100.0  # a smaller label is moved by the noise of the models' outlines as much as by a real offset
FIT = 0.4  # the fit at which a label is on a building
WELL = 0.5  # the fit at which a label sets the shift of the tile
GAIN = 0.1  # what moving must gain, at least
SCALE = 0.4  # the gain that counts in full
TAKEN = 0.3  # share of the moved label that another label may cover before the shift is believed less
WIDTHS = (0.5, 1.0)  # a label wanted by less than half its width is in full, by a whole width or more not at all


def consensus(models: Sequence[Sequence[Shape]]) -> list[tuple[Shape, int]]:
    """The buildings that at least `AGREE` models draw (IoU `SAME`), each as the one that overlaps the others most, with the number of models."""
    clusters: list[list[tuple[int, Shape]]] = []
    for m, shapes in enumerate(models):
        for s in shapes:
            if s.area < A_MIN:
                continue
            for cluster in clusters:
                if m not in {k for k, _ in cluster} and iou(s.geometry, cluster[0][1].geometry) >= SAME:
                    cluster.append((m, s))
                    break
            else:
                clusters.append([(m, s)])
    out: list[tuple[Shape, int]] = []
    for cluster in clusters:
        if len(cluster) >= AGREE:
            best = max(cluster, key=lambda ms: sum(iou(ms[1].geometry, o.geometry) for _, o in cluster))
            out.append((best[1], len(cluster)))
    return out


def fit(label: BaseGeometry, building: BaseGeometry) -> float:
    """How well the label is the building's: the IoU, or `CONTAINED` times the share of the label that is inside it when the label is the smaller."""
    inter = float(label.intersection(building).area)
    if inter == 0.0:
        return 0.0
    score = inter / float(label.union(building).area)
    return max(score, CONTAINED * inter / float(label.area)) if label.area < building.area else score


def best_move(label: BaseGeometry, building: BaseGeometry) -> tuple[float, float, float]:
    """(dx, dy, fit): the label moved so that its centre is the building's, then to the best of the shifts of up to `REFINE` px around it."""
    cx = building.centroid.x - label.centroid.x
    cy = building.centroid.y - label.centroid.y
    best = (cx, cy, -1.0)
    for ex in range(-REFINE, REFINE + 1):
        for ey in range(-REFINE, REFINE + 1):
            score = fit(shapely.affinity.translate(label, cx + ex, cy + ey), building)
            if score > best[2]:
                best = (cx + ex, cy + ey, score)
    return best


def overlap(geometry: BaseGeometry, others: Sequence[BaseGeometry]) -> float:
    """The share of `geometry` that the `others` cover."""
    if not others or geometry.area == 0:
        return 0.0
    return float(geometry.intersection(shapely.union_all(list(others))).area / geometry.area)


@dataclass(frozen=True)
class Alignment:
    surface: np.ndarray  # IoU with the best-overlapping building for the label moved by (dy, dx), at [dy + REACH, dx + REACH]
    dy: int
    dx: int
    iou: float  # at the best shift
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
        together = cv2.matchTemplate(mask, template, cv2.TM_CCORR)  # [dy + REACH, dx + REACH]: the label moved by (dx, dy)
        inside = bx0 >= window[0] and by0 >= window[1] and bx1 <= window[2] and by1 <= window[3]
        ious = together / (area + (float(mask.sum()) if inside else b.area) - together)
        surface = np.where(ious > surface, ious, surface)
        peak = float(ious.max())
        if peak > best:
            best, best_building = peak, k
    if best_building < 0:
        return None
    dy, dx = np.unravel_index(int(np.argmax(surface)), surface.shape)
    return Alignment(surface, int(dy) - REACH, int(dx) - REACH, float(surface[dy, dx]), best_building)


def detect(tile: AuditTile) -> list[Issue]:
    labels = [(i, s) for i, s in enumerate(tile.labels) if s.area >= MIN_AREA]
    aligned = {i: [a for model in tile.models if (a := align(s.geometry, model)) is not None] for i, s in labels}
    wanted = [(a.dy, a.dx) for found in aligned.values() for a in found if a.surface.max() >= WELL]
    tile_shift = (int(np.median([w[0] for w in wanted])), int(np.median([w[1] for w in wanted]))) if len(wanted) >= 3 else (0, 0)
    issues: list[Issue] = []
    for i, label in labels:
        found = [a for a in aligned[i] if a.surface.max() >= FIT]
        if not found:
            continue
        dy, dx = int(np.median([a.dy for a in found])), int(np.median([a.dx for a in found]))
        moved = float(np.hypot(dy - tile_shift[0], dx - tile_shift[1]))
        if moved < MIN_PX:
            continue
        agree = sum(max(abs(a.dy - dy), abs(a.dx - dx)) <= 2 for a in found) / len(tile.models)
        gain = float(np.mean([a.surface[dy + REACH, dx + REACH] - a.surface[tile_shift[0] + REACH, tile_shift[1] + REACH] for a in found]))
        if gain < GAIN:
            continue
        relative = moved / max(float(label.geometry.area) ** 0.5, 1.0)
        others = union([s for j, s in enumerate(tile.labels) if j != i])
        taken = float(
            shapely.affinity.translate(label.geometry, dx - tile_shift[1], dy - tile_shift[0]).intersection(others).area
            / max(label.area, 1.0)
        )
        reach = 1.0 - clamp((relative - WIDTHS[0]) / (WIDTHS[1] - WIDTHS[0]))
        free = 1.0 - 0.8 * clamp(taken / TAKEN)
        confidence = agree * clamp(gain / SCALE) * free * reach * size_factor(label.area, 600.0) * border_factor(label.geometry)
        issues.append(
            Issue(
                "shift",
                tile.key,
                label.geometry,
                clamp(confidence),
                {"dx": dx, "dy": dy, "px": moved, "gain": gain, "agree": agree, "relative": relative, "taken": taken},
            )
        )
    return issues
