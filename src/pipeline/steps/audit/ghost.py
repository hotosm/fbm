"""Ghost: a building that has no label. The models see it, the labels do not cover it.

A model's building is a candidate when the labels cover at most `MAX_COVERED` of it. Candidates of different models that overlap are
one finding. The confidence grows with how many of the models see it, how sure they are (their mean probability), how much of it
the labels leave out and how large it is (a speck is as likely noise); it is lower at the tile border, where only a part is seen.
The area is what the labels leave of the buildings.

    uv run python scripts/ghost.py --dataset build/v1.1 --project 18516
"""

from .appearance import green_share, vegetation_factor
from .common import (
    A_MIN,
    AuditTile,
    Issue,
    Shape,
    agreement,
    border_factor,
    clamp,
    iou,
    size_factor,
    union,
)

MAX_COVERED = 0.25  # share of a predicted building that the labels may cover
SAME = 0.3  # IoU at which two models' buildings are the same finding


def detect(tile: AuditTile) -> list[Issue]:
    labels = union(tile.labels)
    candidates: list[tuple[int, Shape, float]] = []  # model, its building, the share the labels leave out
    for m, shapes in enumerate(tile.models):
        for p in shapes:
            if p.area >= A_MIN:
                left = 1 - p.geometry.intersection(labels).area / p.area
                if left >= 1 - MAX_COVERED:
                    candidates.append((m, p, left))
    clusters: list[list[tuple[int, Shape, float]]] = []
    for candidate in sorted(candidates, key=lambda c: -c[1].score):
        for cluster in clusters:
            if iou(candidate[1].geometry, cluster[0][1].geometry) >= SAME and candidate[0] not in {c[0] for c in cluster}:
                cluster.append(candidate)
                break
        else:
            clusters.append([candidate])
    issues: list[Issue] = []
    for cluster in clusters:
        shapes = [s for _, s, _ in cluster]
        seen = agreement(len(cluster), len(tile.models))
        score = sum(s.score for s in shapes) / len(shapes)
        left = sum(x for _, _, x in cluster) / len(cluster)
        area = union(shapes).difference(labels)
        green = green_share(tile.image, area)
        confidence = seen * score * left * size_factor(area.area) * border_factor(area) * vegetation_factor(green)
        issues.append(
            Issue("ghost", tile.key, area, clamp(confidence), {"models": len(cluster), "score": score, "left": left, "green": green})
        )
    return issues
