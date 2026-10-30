"""Shift from the building channel: one building's label is in the wrong place, while the labels around it are not.

As `shift`, but a label is moved over the probability map of each model, not over its outlines: at every shift of up to `REACH` px the support
of the label is the mean of (2p - 1) over its pixels, 1 on a building, -1 on nothing, so that a label is not rewarded for covering a large
building only in part and a prediction that is cut in two at the model's level does not hide the offset. cv2's cross-correlation does all the
shifts at once. The rest is as in `shift`: the shift of the tile is the median of what its well-fitting labels want, a label is shifted when
the models' shift differs from it by `MIN_PX` and moving by the difference gains `MIN_GAIN` of support.
"""

# pyright: basic
import cv2
import numpy as np
import shapely.affinity
from shapely.geometry.base import BaseGeometry

from .common import AuditTile, Issue, border_factor, clamp, raster, size_factor, union
from .shift import MIN_AREA, MIN_PX, REACH

MIN_GAIN = 0.15  # support that moving the label must gain
FIT = 0.3  # the support at which a label fits a building
WELL = 0.6  # the support at which a label sets the shift of the tile
PEAK = 4  # px around the best shift that belong to its peak; the best fit outside it is the rival
TAKEN = 0.3  # share of the moved label that another label may already cover before the shift is believed less


def surface(label: BaseGeometry, evidence: np.ndarray) -> tuple[np.ndarray, int, int] | None:
    """The support of the label moved by (dy, dx) at [dy + REACH, dx + REACH] over `evidence` (2p - 1), and the best shift."""
    minx, miny, maxx, maxy = label.bounds
    x0, y0 = int(np.floor(minx)), int(np.floor(miny))
    width, height = int(np.ceil(maxx)) - x0 + 1, int(np.ceil(maxy)) - y0 + 1
    template = raster(label, x0, y0, width, height)
    area = float(template.sum())
    if area == 0:
        return None
    window = np.full((height + 2 * REACH, width + 2 * REACH), -1.0, np.float32)  # outside the tile there is no building
    sx0, sy0 = max(x0 - REACH, 0), max(y0 - REACH, 0)
    sx1, sy1 = min(x0 + width + REACH, evidence.shape[1]), min(y0 + height + REACH, evidence.shape[0])
    window[sy0 - (y0 - REACH) : sy1 - (y0 - REACH), sx0 - (x0 - REACH) : sx1 - (x0 - REACH)] = evidence[sy0:sy1, sx0:sx1]
    support = cv2.matchTemplate(window, template, cv2.TM_CCORR) / area
    dy, dx = np.unravel_index(int(np.argmax(support)), support.shape)
    return support, int(dy) - REACH, int(dx) - REACH


def rival(support: np.ndarray, dy: int, dx: int) -> float:
    """The best support at a shift more than `PEAK` px from (dy, dx): a second place that fits nearly as well makes the shift ambiguous (a row
    of alike houses fits at every house)."""
    yy, xx = np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1]
    far = np.maximum(np.abs(yy - dy), np.abs(xx - dx)) > PEAK
    return float(support[far].max()) if far.any() else -1.0


def detect(tile: AuditTile) -> list[Issue]:
    if not tile.masks:
        return []
    evidence = [2 * m - 1 for m in tile.masks]
    labels = [(i, s) for i, s in enumerate(tile.labels) if s.area >= MIN_AREA]
    fits = {i: [surface(s.geometry, e) for e in evidence] for i, s in labels}
    wanted = [(f[1], f[2]) for found in fits.values() for f in found if f is not None and f[0].max() >= WELL]
    tile_shift = (int(np.median([w[0] for w in wanted])), int(np.median([w[1] for w in wanted]))) if len(wanted) >= 3 else (0, 0)
    issues: list[Issue] = []
    for i, label in labels:
        found = [f for f in fits[i] if f is not None and f[0].max() >= FIT]
        if not found:
            continue
        dy, dx = int(np.median([f[1] for f in found])), int(np.median([f[2] for f in found]))
        moved = np.hypot(dy - tile_shift[0], dx - tile_shift[1])
        if moved < MIN_PX:
            continue
        agree = sum(max(abs(f[1] - dy), abs(f[2] - dx)) <= 2 for f in found) / len(tile.masks)
        surfaces = [f[0] for f in found]
        gain = float(np.mean([s[dy + REACH, dx + REACH] - s[tile_shift[0] + REACH, tile_shift[1] + REACH] for s in surfaces]))
        if gain < MIN_GAIN:
            continue
        mean = np.mean(surfaces, 0)
        unique = clamp((mean[dy + REACH, dx + REACH] - rival(mean, dy, dx)) / 0.3)  # 1 for a peak with no rival
        relative = float(moved) / max(float(label.area) ** 0.5, 1.0)  # in label widths: a label that is wanted a whole width away is matched to another building
        reach = 1.0 - clamp((relative - 0.5) / 0.5)
        others = union([s for j, s in enumerate(tile.labels) if j != i])
        moved_label = shapely.affinity.translate(label.geometry, dx - tile_shift[1], dy - tile_shift[0])
        taken = float(moved_label.intersection(others).area / max(label.area, 1.0))  # the place it is wanted at is another label's
        free = 1.0 - clamp(taken / TAKEN) * 0.8
        confidence = agree * clamp(gain / 0.8) * unique * reach * free * size_factor(label.area, 600.0) * border_factor(label.geometry)
        issues.append(
            Issue("shift", tile.key, label.geometry, clamp(confidence), {"dx": dx, "dy": dy, "px": float(moved), "gain": gain, "agree": agree, "unique": unique, "relative": relative, "taken": taken})
        )
    return issues
