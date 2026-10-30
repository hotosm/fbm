"""Shift, second version: one building's label is in the wrong place, while the labels around it are not.

A label is moved over what the models see by every shift of up to `REACH` px, and the shift that fits best is what the models want for it
(cv2's cross-correlation does all the shifts at once). The evidence is either the probability maps of the models (the building channel,
`detect`: the support of a label is the mean of 2p - 1 over its pixels) or their outlines (`detect_outlines`: the IoU with the best building).
The shift of the tile is the median of what its well-fitting labels want, so that a shift of the whole tile (or project) is not a label's own.

What the reviews found about the first version: a label that fits a building very well after the shift is often just a label of one house
matched to the next one, so the fit alone says nothing (it ranks real shifts below false alarms). What separates them is where the label is
wanted: a real offset moves the label to free ground (`taken` is the share of the moved label that another label already covers, a false match
lands on the neighbour's label), and not further than the label is wide (`relative`). The confidence is the gain in fit, how many models
agree, and those two, so a shift is believed when it moves a label to a free place by a fraction of its width.
"""

# pyright: basic
from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np
import shapely.affinity
from shapely.geometry.base import BaseGeometry

from .common import AuditTile, Issue, border_factor, clamp, raster, size_factor, union
from .shift import MIN_AREA, MIN_PX, REACH, align

TAKEN = 0.3  # share of the moved label that another label may cover before the shift is believed less
WIDTHS = (0.5, 1.0)  # a label wanted by less than half its width is in full, by a whole width or more not at all


@dataclass(frozen=True)
class Source:
    """How the fit of a label at every shift is measured, and what counts."""

    fit: float  # the fit at which a label is on a building
    well: float  # the fit at which a label sets the shift of the tile
    gain: float  # what moving must gain, at least
    scale: float  # the gain that counts in full


Fit = tuple[np.ndarray, int, int]  # the fit at [dy + REACH, dx + REACH], and the best shift

MASKS = Source(fit=0.3, well=0.6, gain=0.1, scale=0.5)
OUTLINES = Source(fit=0.4, well=0.5, gain=0.1, scale=0.4)


def support(label: BaseGeometry, evidence: np.ndarray) -> Fit | None:
    """The support of the label moved by (dy, dx) over `evidence` (2p - 1), at [dy + REACH, dx + REACH]."""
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
    surface = cv2.matchTemplate(window, template, cv2.TM_CCORR) / area
    dy, dx = np.unravel_index(int(np.argmax(surface)), surface.shape)
    return surface, int(dy) - REACH, int(dx) - REACH


def fits_masks(tile: AuditTile, label: BaseGeometry) -> list[Fit]:
    found = [support(label, 2 * m - 1) for m in tile.masks]
    return [f for f in found if f is not None]


def fits_outlines(tile: AuditTile, label: BaseGeometry) -> list[Fit]:
    found = [align(label, model) for model in tile.models]
    return [(a.surface, a.dy, a.dx) for a in found if a is not None]


def judge(tile: AuditTile, fits_of: Callable[[AuditTile, BaseGeometry], list[Fit]], source: Source) -> list[Issue]:
    labels = [(i, s) for i, s in enumerate(tile.labels) if s.area >= MIN_AREA]
    fits = {i: fits_of(tile, s.geometry) for i, s in labels}
    wanted = [(f[1], f[2]) for found in fits.values() for f in found if f[0].max() >= source.well]
    tile_shift = (int(np.median([w[0] for w in wanted])), int(np.median([w[1] for w in wanted]))) if len(wanted) >= 3 else (0, 0)
    models = len(tile.masks) if fits_of is fits_masks else len(tile.models)
    issues: list[Issue] = []
    for i, label in labels:
        found = [f for f in fits[i] if f[0].max() >= source.fit]
        if not found:
            continue
        dy, dx = int(np.median([f[1] for f in found])), int(np.median([f[2] for f in found]))
        moved = float(np.hypot(dy - tile_shift[0], dx - tile_shift[1]))
        if moved < MIN_PX:
            continue
        agree = sum(max(abs(f[1] - dy), abs(f[2] - dx)) <= 2 for f in found) / models
        gain = float(np.mean([f[0][dy + REACH, dx + REACH] - f[0][tile_shift[0] + REACH, tile_shift[1] + REACH] for f in found]))
        if gain < source.gain:
            continue
        relative = moved / max(float(label.geometry.area) ** 0.5, 1.0)
        others = union([s for j, s in enumerate(tile.labels) if j != i])
        taken = float(shapely.affinity.translate(label.geometry, dx - tile_shift[1], dy - tile_shift[0]).intersection(others).area / max(label.area, 1.0))
        reach = 1.0 - clamp((relative - WIDTHS[0]) / (WIDTHS[1] - WIDTHS[0]))
        free = 1.0 - 0.8 * clamp(taken / TAKEN)
        confidence = agree * clamp(gain / source.scale) * free * reach * size_factor(label.area, 600.0) * border_factor(label.geometry)
        issues.append(
            Issue("shift", tile.key, label.geometry, clamp(confidence), {"dx": dx, "dy": dy, "px": moved, "gain": gain, "agree": agree, "relative": relative, "taken": taken})
        )
    return issues


def detect(tile: AuditTile) -> list[Issue]:
    return judge(tile, fits_masks, MASKS) if tile.masks else []


def detect_outlines(tile: AuditTile) -> list[Issue]:
    return judge(tile, fits_outlines, OUTLINES)


def detect_both(tile: AuditTile) -> list[Issue]:
    """The mean of the confidence from the outlines and from the building channel (0 where one of them finds no shift), for each label."""
    found: dict[tuple[float, ...], list[Issue]] = {}
    for issue in [*detect_outlines(tile), *detect(tile)]:
        found.setdefault(tuple(issue.area.bounds), []).append(issue)
    out: list[Issue] = []
    for same in found.values():
        mean = sum(i.confidence for i in same) / 2
        out.append(replace(same[0], confidence=mean, detail={**same[0].detail, "sources": float(len(same))}))
    return out
