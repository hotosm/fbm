"""Geometry: a label that covers only part of its building, or more than it.

The label is moved to where it fits a model's building best (the offset is `shift`'s problem) and compared with that building.
It is partial when it lies inside the building and has at most `PART` of its area, and the other labels do not cover the rest (those would be
`shedding`); it is too much when the building lies inside it and it has at least `EXCESS` times the area, and holds no other building (those
would be `merging`). The confidence grows with how far the area ratio is from 1 and with how many models agree on the kind; it is lower at
the tile border. The area is where the label and the building differ.

    uv run python scripts/geometry.py --dataset build/v1.1 --project 18516
"""

import shapely.affinity

from .appearance import green_share, vegetation_factor
from .common import A_MIN, AuditTile, Issue, border_factor, clamp, union
from .shift import align

PART = 0.7  # the label has at most this share of the building's area
EXCESS = 1.4  # the label has at least this many times the building's area
EXCESS_FACTOR = 0.75  # a label with too much was a false alarm in half of the votes, one with too little in a third
INSIDE = 0.85  # the share of the smaller of the two that lies inside the other
REST = 0.3  # the other labels may cover at most this share of the building for the label to be only a part of it (a shed building's other pieces cover the rest)


def detect(tile: AuditTile) -> list[Issue]:
    issues: list[Issue] = []
    labels = union(tile.labels)
    for label in tile.labels:
        if label.area < 2 * A_MIN or label.clipped:
            continue
        verdicts: list[tuple[str, float, float]] = []  # kind, how far from a match, the area where they differ
        differs = label.geometry
        for model in tile.models:
            a = align(label.geometry, model)
            if a is None or a.iou < 0.25:
                continue
            moved = shapely.affinity.translate(label.geometry, a.dx, a.dy)
            building = model[a.building].geometry
            inter = moved.intersection(building).area
            ratio = moved.area / building.area
            others = union([s for s in tile.labels if s is not label])
            if inter / moved.area >= INSIDE and ratio <= PART and building.intersection(others).area / building.area <= REST:
                verdicts.append(("part", 1 - ratio, float(moved.symmetric_difference(building).area)))
                differs = moved.symmetric_difference(building)
            elif (
                inter / building.area >= INSIDE
                and ratio >= EXCESS
                and not any(
                    b is not model[a.building] and b.area >= A_MIN and b.geometry.intersection(moved).area / b.area >= 0.5 for b in model
                )
            ):
                verdicts.append(("excess", 1 - 1 / ratio, float(moved.symmetric_difference(building).area)))
                differs = moved.symmetric_difference(building)
        for kind in ("part", "excess"):
            same = [v for v in verdicts if v[0] == kind]
            if not same:
                continue
            agree = len(same) / len(tile.models)
            off = sum(v[1] for v in same) / len(same)
            green = green_share(tile.image, differs)
            confidence = (
                agree * clamp(off / 0.5) * border_factor(differs) * vegetation_factor(green) * (EXCESS_FACTOR if kind == "excess" else 1.0)
            )
            issues.append(
                Issue(
                    "geometry",
                    tile.key,
                    differs,
                    clamp(confidence),
                    {"kind": 0.0 if kind == "part" else 1.0, "off": off, "agree": agree, "green": green},
                )
            )
    del labels
    return issues
