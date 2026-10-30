"""Shedding: one building has been labelled as several. A model sees one building where there are two or more labels.

A model's building is a candidate when two or more labels lie mostly inside it (`INSIDE` of each label), together cover `COVER` of it, and
no label alone matches it (IoU `MATCH`). The models that see the same labels in one building agree. Attached houses and terraces are
where this goes wrong: a model may merge what is two buildings, so the confidence grows with how many models merge them, not
just one, and with how much of the building the labels cover. The area is the building.

    uv run python scripts/shedding.py --dataset build/v1.1 --project 18516
"""

from .appearance import seam_edge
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

INSIDE = 0.6  # the share of a label that lies in the building for it to be a piece of it
COVER = 0.6  # the share of the building that its pieces cover
MATCH = 0.6  # a label with this IoU with the building is the building's label, not a piece
SMALLEST = 0.12  # the share of the building that a piece must be


def groups(tile: AuditTile, model: list[Shape]) -> list[tuple[frozenset[int], Shape]]:
    """The labels that this model's buildings are made of, by building."""
    inter = overlaps(model, tile.labels)
    found: list[tuple[frozenset[int], Shape]] = []
    for b, building in enumerate(model):
        if building.area < 2 * A_MIN:
            continue
        pieces = [
            j for (i, j), area in inter.items() if i == b and area / tile.labels[j].area >= INSIDE and area / building.area >= SMALLEST
        ]
        covered = len(pieces) >= 2 and union([tile.labels[j] for j in pieces]).intersection(building.geometry).area / building.area >= COVER
        if covered and all(iou(tile.labels[j].geometry, building.geometry) < MATCH for j in pieces):
            found.append((frozenset(pieces), building))
    return found


def detect(tile: AuditTile) -> list[Issue]:
    per_model = [groups(tile, model) for model in tile.models]
    seen: list[tuple[frozenset[int], list[Shape]]] = []  # the labels of a group, and the models' buildings that hold them
    for found in per_model:
        for pieces, building in found:
            for known in seen:
                if len(pieces & known[0]) / len(pieces | known[0]) >= 0.5:
                    known[1].append(building)
                    break
            else:
                seen.append((pieces, [building]))
    issues: list[Issue] = []
    for pieces, buildings in seen:
        building = max(buildings, key=lambda b: b.area)
        covered = union([tile.labels[j] for j in pieces]).intersection(building.geometry).area / building.area
        a, b = sorted((tile.labels[j] for j in pieces), key=lambda s: -s.area)[:2]
        seam = seam_edge(tile.image, a.geometry, b.geometry)
        separate = (
            1.0 if seam is None else 1.0 - 0.35 * clamp((seam - 1.5) / 1.5)
        )  # a clear edge between the labels: two buildings, not one cut in two
        confidence = (
            agreement(len(buildings), len(tile.models))
            * covered
            * size_factor(building.area, 200.0)
            * border_factor(building.geometry)
            * separate
        )
        issues.append(
            Issue(
                "shedding",
                tile.key,
                building.geometry,
                clamp(confidence),
                {"pieces": float(len(pieces)), "models": float(len(buildings)), "covered": covered, "seam": -1.0 if seam is None else seam},
            )
        )
    return issues
