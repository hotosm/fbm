"""What each step proposes for the review: a `Step` is a function from the tiles of one project to `Suggestion`s, and `STEPS` names them.

A step never changes a label. It says what could be done to a building (add a label, remove one, move or turn one, or only that something is wrong), and the
reviewers decide (`pipeline.review`). To add a step, write a function here that returns suggestions and put it in `STEPS`: the findings, the viewer and the compile
take the kind from the suggestion, so nothing else has to know about it.

  square     add a label for a square building that has none
  replace    replace a label that fits its square building badly by a square
  shift      move a label that sits a few pixels off its building
  far        move a label to a free building a long way off
  rotate     turn a label to the angle of its building
  empty      remove a label that sits over nothing (most models draw no building there)
  shedding, merging, geometry   the detectors that see a problem and have no fix
"""

from collections.abc import Mapping
from math import hypot

import numpy as np
import shapely
import shapely.affinity
from pydantic import JsonValue
from shapely.geometry.base import BaseGeometry

from golden.tiles import metres_per_px
from pipeline.base import Key, TileMeta
from pipeline.review.suggest import AROUND, Step, Suggestion, wholes, world
from pipeline.steps import geometry, ghost, merging, shedding, shift
from pipeline.steps.add_labels import missing_squares, replacements
from pipeline.steps.building_rotation import rotations, turned
from pipeline.steps.common import A_MIN, SIZE, AuditTile, Detector, Issue, iou, size_factor

MIN_AREA_M2 = 20.0  # a smaller building is a shed or a part of one: a square is suggested for buildings
MIN_MOVE = 3.0  # px: a shift of less is not worth a finding
MIN_FIT = 0.4  # fit with a building that a moved label needs for the move to be believed
FAR = 100.0  # px between a label and the free building that it is moved onto, at the most
FIT_NOW = 0.5  # fit with a building that a label has, above which it is where it belongs
AGREE = 3  # models that draw a free building
COVERED = 0.2  # share of a building that a label covers for it to have one
TRIED = 6  # nearest free buildings that a label is tried on
SEEN = 0.05  # share of a label that a model's buildings may cover for the model to see nothing there
BLIND = 3  # models that see nothing under a label for it to be over nothing
MIN_SCORE = 0.15  # a detector's issues with a lower raw score are noise


def _number(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


def suggest_squares(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    out: list[Suggestion] = []
    for key, tile in tiles.items():
        mx, my = metres_per_px(TileMeta(key[0], key[1], key[2], SIZE, SIZE))
        for fit, count in missing_squares(tile.labels, tile.models):
            area = fit.size**2 * mx * my
            if area < MIN_AREA_M2:
                continue
            data: dict[str, JsonValue] = {
                "iou": _number(fit.iou),
                "side": _number(fit.size, 1),
                "angle": _number(fit.angle % 90, 1),
                "models": count,
                "area_m2": _number(area, 1),
            }
            out.append(Suggestion("square", "add", key, None, None, fit.geometry, _number(fit.iou), data))
    return out


def suggest_replacements(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    homes = wholes(tiles)
    out: list[Suggestion] = []
    for key, tile in tiles.items():
        for label, fit, count, now in replacements(tile.labels, tile.models):
            home, whole = homes[label.osm_id]
            data: dict[str, JsonValue] = {
                "label_iou": _number(now),
                "label_area": round(label.area),
                "side": _number(fit.size, 1),
                "angle": _number(fit.angle % 90, 1),
                "iou": _number(fit.iou),
                "models": count,
            }
            out.append(Suggestion("replace", "modify", key, label.osm_id, world(key, home, whole), fit.geometry, _number(fit.iou), data))
    return out


def suggest_shifts(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    """A shift for every label that has one of more than `MIN_MOVE` px, whether or not the audit flagged it: the outline detector finds the labels that the
    models want elsewhere, and the move is refined against the building that at least three models agree on."""
    homes = wholes(tiles)
    out: list[Suggestion] = []
    for tile in tiles.values():
        consensus = shift.consensus(tile.models)
        for issue in shift.detect(tile):
            label = next((s for s in tile.labels if s.geometry.equals(issue.area)), None)
            if label is None:
                continue
            dx, dy = float(issue.detail["dx"]), float(issue.detail["dy"])
            moved = shapely.affinity.translate(label.geometry, dx, dy)
            best = max(((iou(moved, b.geometry), b, c) for b, c in consensus), key=lambda t: t[0], default=None)
            if best is None or best[0] < MIN_FIT:
                continue
            rdx, rdy, fit = shift.best_move(label.geometry, best[1].geometry)
            if fit < best[0]:
                rdx, rdy, fit = dx, dy, best[0]
            if hypot(rdx, rdy) <= MIN_MOVE:
                continue
            others = [o.geometry for o in tile.labels if o.osm_id != label.osm_id]
            if shift.overlap(shapely.affinity.translate(label.geometry, rdx, rdy), others) > shift.SUGGEST_OVERLAP:
                continue  # it would sit on other labels: the building there has a label already
            home, whole = homes[label.osm_id]
            data: dict[str, JsonValue] = {
                "dx": _number(rdx, 1),
                "dy": _number(rdy, 1),
                "px": _number(hypot(rdx, rdy), 1),
                "fit0": _number(shift.fit(label.geometry, best[1].geometry)),
                "fit1": _number(fit),
                "agree": round(float(issue.detail["agree"]) * 4),
                "models": best[2],
                "near_labels": sum(1 for g in others if g.distance(label.geometry) < 25),
            }
            out.append(
                Suggestion(
                    "shift", "modify", home, label.osm_id, whole, shapely.affinity.translate(whole, rdx, rdy), issue.confidence, data
                )
            )
    return out


def suggest_far(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    """The labels that sit far from their building: a free building, up to `FAR` px off (which may be in the next tile), that fits them."""
    homes = wholes(tiles)
    buildings = {key: [(b.geometry, c) for b, c in shift.consensus(t.models) if b.area >= A_MIN] for key, t in tiles.items()}
    out: list[Suggestion] = []
    for osm_id, (home, whole) in homes.items():
        if whole.area < A_MIN:
            continue
        near_buildings: list[tuple[BaseGeometry, int]] = []
        near_labels: list[BaseGeometry] = []
        for dx, dy in AROUND:
            key = (home[0], home[1] + dx, home[2] + dy)
            if key not in tiles:
                continue
            near_buildings += [(world(home, key, g), c) for g, c in buildings[key]]
            near_labels += [world(home, key, s.geometry) for s in tiles[key].labels if s.osm_id != osm_id]
        now = max((shift.fit(whole, g) for g, _ in near_buildings if g.intersects(whole)), default=0.0)
        if now >= FIT_NOW:
            continue
        free = [
            (g, c)
            for g, c in near_buildings
            if c >= AGREE and g.distance(whole) <= FAR and not any(g.intersection(label).area / g.area >= COVERED for label in near_labels)
        ]
        free.sort(key=lambda gc: gc[0].centroid.distance(whole.centroid))
        fits = sorted(((shift.best_move(whole, g), c) for g, c in free[:TRIED]), key=lambda t: -t[0][2])
        if not fits:
            continue
        (dx, dy, fit), count = fits[0]
        data: dict[str, JsonValue] = {
            "dx": _number(dx, 1),
            "dy": _number(dy, 1),
            "px": _number(float(np.hypot(dx, dy)), 1),
            "far_fit": _number(fit),
            "second_fit": _number(fits[1][0][2]) if len(fits) > 1 else 0.0,
            "models": count,
            "fit_now": _number(now),
            "near_labels": sum(1 for label in near_labels if label.distance(whole) < 25),
        }
        out.append(Suggestion("far", "modify", home, osm_id, whole, shapely.affinity.translate(whole, dx, dy), _number(fit), data))
    return out


def suggest_rotations(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    """The labels that a turn fits to their building better: the label as a whole, turned about its centre and nudged."""
    homes = wholes(tiles)
    out: list[Suggestion] = []
    for tile in tiles.values():
        for turn in rotations(tile.labels, tile.models):
            osm_id = tile.labels[turn.label].osm_id
            home, whole = homes[osm_id]
            data: dict[str, JsonValue] = {
                "angle": turn.angle,
                "dx": turn.dx,
                "dy": turn.dy,
                "iou": _number(turn.iou),
                "iou_flat": _number(turn.iou_flat),
                "iou_now": _number(turn.iou_now),
                "models": turn.models,
            }
            out.append(
                Suggestion("rotate", "modify", home, osm_id, whole, turned(whole, turn.angle, turn.dx, turn.dy), _number(turn.iou), data)
            )
    return out


def _detail(issue: Issue) -> dict[str, JsonValue]:
    return {key: value for key, value in issue.detail.items()}


def suggest_empty(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
    """The labels that sit over nothing: at least `BLIND` of the models draw no building under it (`SEEN` of it at most). A label that the tile border cuts is
    left alone, as only a part of it is seen. The label is removed as a whole."""
    homes = wholes(tiles)
    out: list[Suggestion] = []
    for tile in tiles.values():
        for label in tile.labels:
            if label.clipped or label.area < A_MIN:
                continue
            blind = sum(
                1
                for model in tile.models
                if shapely.union_all([b.geometry for b in model]).intersection(label.geometry).area / label.area <= SEEN
            )
            if blind < BLIND:
                continue
            home, whole = homes[label.osm_id]
            score = (
                blind / len(tile.models) * size_factor(label.area, 600.0)
            )  # a large label over nothing is more likely a mistake than a speck
            out.append(
                Suggestion("empty", "remove", home, label.osm_id, whole, None, _number(score), {"blind": blind, "area": round(label.area)})
            )
    return out


def detector_step(detect: Detector) -> Step:
    """A step for a detector that has no fix to propose: the area that it doubts, for the reviewers to confirm or to clear."""

    def step(tiles: Mapping[Key, AuditTile]) -> list[Suggestion]:
        return [
            Suggestion(issue.kind, "none", key, None, issue.area, None, issue.confidence, _detail(issue))
            for key, tile in tiles.items()
            for issue in detect(tile)
            if issue.confidence >= MIN_SCORE
        ]

    return step


STEPS: dict[str, Step] = {
    "square": suggest_squares,
    "replace": suggest_replacements,
    "shift": suggest_shifts,
    "far": suggest_far,
    "rotate": suggest_rotations,
    "empty": suggest_empty,
    "ghost": detector_step(ghost.detect),
    "shedding": detector_step(shedding.detect),
    "merging": detector_step(merging.detect),
    "geometry": detector_step(geometry.detect),
}
