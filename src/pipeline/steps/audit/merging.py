"""Merging: one label covers several buildings. The models see two or more buildings where there is one label.

A label is a candidate when two or more of a model's buildings lie mostly inside it (`INSIDE` of each building), together cover `COVER` of
it, and no building alone matches it (IoU `MATCH`). The confidence grows with how many models split it, with how much of the label the parts
cover and with how far apart the parts are (parts that touch may be one building with a ridge); it is lower at the tile border. The area is the label.

    uv run python scripts/merging.py --dataset build/v1.1 --project 18516
"""

from .appearance import seam_edge, solidity
from .common import (
    A_MIN,
    AuditTile,
    Issue,
    Shape,
    agreement,
    border_factor,
    clamp,
    iou,
    overlaps,
    size_factor,
    union,
)

INSIDE = 0.6  # the share of a building that lies in the label for it to be one of the buildings the label covers
COVER = 0.6  # the share of the label that the buildings cover
MATCH = 0.6  # a building with this IoU with the label is the label's building, not one of several
SMALLEST = 0.12  # the share of the label that a building must be
APART = 3.0  # px between two buildings that make them clearly two


def parts(tile: AuditTile, model: list[Shape], j: int) -> list[Shape]:
    """The buildings of this model that the label `j` is made of."""
    label = tile.labels[j]
    inter = overlaps(model, [label])
    inside = [
        model[i]
        for (i, _), area in inter.items()
        if model[i].area >= A_MIN and area / model[i].area >= INSIDE and area / label.area >= SMALLEST
    ]
    if (
        len(inside) >= 2
        and union(inside).intersection(label.geometry).area / label.area >= COVER
        and all(iou(b.geometry, label.geometry) < MATCH for b in inside)
    ):
        return inside
    return []


def detect(tile: AuditTile) -> list[Issue]:
    issues: list[Issue] = []
    for j, label in enumerate(tile.labels):
        if label.area < 3 * A_MIN:
            continue
        found = [p for model in tile.models if (p := parts(tile, model, j))]
        if not found:
            continue
        best = max(found, key=len)
        covered = union(best).intersection(label.geometry).area / label.area
        gap = min(a.geometry.distance(b.geometry) for k, a in enumerate(best) for b in best[k + 1 :])
        separated = clamp(0.5 + gap / (2 * APART), 0.5, 1.0)
        compact = solidity(label.geometry)
        a, b = sorted(best, key=lambda s: -s.area)[:2]
        seam = seam_edge(tile.image, a.geometry, b.geometry)
        one_roof = 1.0 - 0.7 * clamp(
            (compact - 0.93) / 0.05
        )  # a compact label is one roof that is dark on one side more often than two buildings
        visible = 1.0 if seam is None else 0.65 + 0.35 * clamp((seam - 1.0) / 1.5)  # and there is no edge between the parts
        confidence = (
            agreement(len(found), len(tile.models))
            * covered
            * separated
            * size_factor(label.area, 200.0)
            * border_factor(label.geometry)
            * one_roof
            * visible
        )
        issues.append(
            Issue(
                "merging",
                tile.key,
                label.geometry,
                clamp(confidence),
                {
                    "parts": float(len(best)),
                    "models": float(len(found)),
                    "covered": covered,
                    "gap": float(gap),
                    "solidity": compact,
                    "seam": -1.0 if seam is None else seam,
                },
            )
        )
    return issues
