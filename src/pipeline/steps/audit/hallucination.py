"""Hallucination: a label on something that is not a building. None of the models sees a building there.

A label is a candidate when the models' buildings cover at most `MAX_SEEN` of it, for at least half of the models. The confidence grows
with how many models see nothing, how little they see and how large the label is; it is lower at the tile border.

    uv run python scripts/hallucination.py --dataset build/v1.1 --project 18516
"""

from .appearance import green_share, vegetation_factor
from .common import (
    A_MIN,
    AuditTile,
    Issue,
    agreement,
    border_factor,
    clamp,
    size_factor,
    union,
)

MAX_SEEN = 0.25  # share of a label that a model's buildings may cover for the model to see nothing


def detect(tile: AuditTile) -> list[Issue]:
    predicted = [union(shapes) for shapes in tile.models]
    issues: list[Issue] = []
    for label in tile.labels:
        if label.area < A_MIN:
            continue
        seen = [label.geometry.intersection(p).area / label.area for p in predicted]
        blind = agreement(sum(s <= MAX_SEEN for s in seen), len(seen))
        if blind < 0.5:
            continue
        little = 1 - sum(seen) / len(seen)
        green = green_share(tile.image, label.geometry)
        confidence = blind * little * size_factor(label.area) * border_factor(label.geometry) * vegetation_factor(green)
        issues.append(
            Issue("hallucination", tile.key, label.geometry, clamp(confidence), {"blind": blind, "seen": 1 - little, "green": green})
        )
    return issues
