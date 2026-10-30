"""Ghost from the building channel: a building that has no label, found in the models' probability maps instead of their outlines.

The outlines of a model are cut out of its map at one level, and a building that two models draw as one, or that one draws in halves, changes
what is found. Here the evidence is the pixels that at least one model calls a building (probability `LEVEL` or more) that no label lies within
`NEAR` px of (a label that is a few pixels off is not a missing building). What is left after the thin edges are opened away is the finding, one
for each connected piece with `A_MIN` px² or more. The confidence grows with how many models call most of the piece a building, how sure they are
(the mean probability of all the models in it), how little of the buildings around it the labels already cover and how large it is; it is
lower at the tile border and where it is vegetation. The area is the piece.
"""

# pyright: basic
import cv2
import numpy as np
from shapely.geometry import Polygon

from .appearance import green_share, vegetation_factor
from .common import A_MIN, AuditTile, Issue, border_factor, clamp, raster, size_factor

LEVEL = 0.5  # mean probability at which a pixel is a building
NEAR = 3  # px around a label where a building is its offset, not a missing label
OPEN = 3  # px: the size of the kernel that removes the thin strips between a label and its building
MAX_COVERED = 0.5  # share of the building mass around the piece (within `NEAR` px) that the labels may cover


def pieces(mask: np.ndarray) -> list[tuple[np.ndarray, Polygon]]:
    """The connected pieces of a boolean mask as (mask, polygon in px) pairs."""
    count, labelled = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    out: list[tuple[np.ndarray, Polygon]] = []
    for i in range(1, count):
        part = labelled == i
        contours, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            ring = contour[:, 0, :].astype(float)
            if len(ring) >= 3:
                polygon = Polygon(ring + [[0.5, 0.5]]).buffer(0.5, join_style="mitre")  # the outline of the pixel centres, grown to the pixel edges
                if not polygon.is_empty:
                    out.append((part, polygon))
    return out


def detect(tile: AuditTile) -> list[Issue]:
    if not tile.masks:
        return []
    mean = np.mean(tile.masks, axis=0)
    best = np.max(tile.masks, axis=0)
    labelled = np.zeros((256, 256), np.uint8)
    for s in tile.labels:
        labelled |= (raster(s.geometry, 0, 0, 256, 256) > 0).astype(np.uint8)
    near = cv2.dilate(labelled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR + 1,) * 2)) > 0
    evidence = (best >= LEVEL) & ~near
    evidence = cv2.morphologyEx(evidence.astype(np.uint8), cv2.MORPH_OPEN, np.ones((OPEN, OPEN), np.uint8)) > 0
    issues: list[Issue] = []
    for part, polygon in pieces(evidence):
        area = float(part.sum())
        if area < A_MIN:
            continue
        around = cv2.dilate(part.astype(np.uint8), np.ones((2 * NEAR + 1,) * 2, np.uint8)) > 0
        around &= ~part & (best >= LEVEL)  # the buildings that touch the piece
        covered = float((around & (labelled > 0)).sum()) / max(float(around.sum()) + area, 1.0)
        left = 1.0 - covered
        if covered > MAX_COVERED:
            continue
        seen = float(np.mean([float(((m >= LEVEL) & part).sum()) / area >= 0.5 for m in tile.masks]))
        sure = float(mean[part].mean())
        green = green_share(tile.image, polygon)
        confidence = seen * sure * (1 - covered) * size_factor(area) * border_factor(polygon) * vegetation_factor(green)
        issues.append(Issue("ghost", tile.key, polygon, clamp(confidence), {"models": seen, "score": sure, "left": left, "green": green, "covered": covered}))
    return issues
