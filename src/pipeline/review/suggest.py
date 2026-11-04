"""What a step proposes, and how it becomes a finding.

A step looks at the tiles of one project (`AuditTile`: the labels, and the buildings of several models, in pixels of each tile) and returns `Suggestion`s: a
building and what could be done to it. It never changes a label. A suggestion is in the pixels of one tile (`key`), where it may reach outside it, because a
building that crosses a tile border is one building: `wholes` joins its pieces, so that a finding moves or removes the label as a whole.
`to_finding` makes the finding that reviewers see: lon/lat geometry, a stable id, and the labels and the models' buildings round it.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import shapely
import shapely.affinity
from pydantic import JsonValue
from shapely.geometry.base import BaseGeometry

from pipeline.base import Key
from pipeline.review.schema import Action, Finding, finding_id
from pipeline.steps.common import SIZE, AuditTile, to_lonlat

CONTEXT_PX = 110.0  # the labels and buildings within this distance of a finding are drawn round it
SIMPLIFY_LABELS, SIMPLIFY_MODELS = 0.3, 0.4  # px: the outlines of the context are drawn, not measured
AROUND = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # a tile and its 8 neighbours


@dataclass(frozen=True)
class Suggestion:
    kind: str  # why: square, shift, far, replace, rotate, empty, or what an audit detector calls it
    action: Action
    key: Key  # the tile whose pixels `before` and `after` are in
    osm_id: int | None  # the label it is about; none for a building that has no label
    before: BaseGeometry | None  # the label as a whole as it is, or for `none` the area that is doubted; none for `add`
    after: BaseGeometry | None  # the label as it would be; none for `remove` and `none`
    score: float  # how sure the step is, in [0, 1]
    data: dict[str, JsonValue] = field(default_factory=dict[str, JsonValue])


Step = Callable[[Mapping[Key, AuditTile]], list[Suggestion]]  # the tiles of one project in, what to look at out


def world(home: Key, key: Key, geometry: BaseGeometry) -> BaseGeometry:
    """A geometry in the pixels of tile `key`, in those of tile `home`."""
    return shapely.affinity.translate(geometry, (key[1] - home[1]) * SIZE, (key[2] - home[2]) * SIZE)


def wholes(tiles: Mapping[Key, AuditTile]) -> dict[int, tuple[Key, BaseGeometry]]:
    """Each label as one building: the tile that holds most of it, and all its pieces in the pixels of that tile."""
    pieces: defaultdict[int, list[tuple[Key, BaseGeometry]]] = defaultdict(list)
    for key, tile in tiles.items():
        for label in tile.labels:
            pieces[label.osm_id].append((key, label.geometry))
    out: dict[int, tuple[Key, BaseGeometry]] = {}
    for osm_id, found in pieces.items():
        home = max(found, key=lambda piece: piece[1].area)[0]
        out[osm_id] = (home, shapely.union_all([world(home, key, g) for key, g in found]))
    return out


def wkt(geometry: BaseGeometry, digits: int = 8) -> str:
    return shapely.to_wkt(geometry, rounding_precision=digits)


def context(s: Suggestion, tiles: Mapping[Key, AuditTile]) -> tuple[list[str], list[str]]:
    """The other labels and the first model's buildings of the 3 x 3 tiles round the suggestion, within `CONTEXT_PX` of it, as lon/lat WKT."""
    focus = shapely.union_all([g for g in (s.before, s.after) if g is not None])

    def drawn(geometry: BaseGeometry, key: Key, tolerance: float) -> list[str]:
        moved = world(s.key, key, geometry)
        return [wkt(to_lonlat(moved.simplify(tolerance), s.key), 7)] if moved.distance(focus) <= CONTEXT_PX else []

    labels: list[str] = []
    models: list[str] = []
    for dx, dy in AROUND:
        key = (s.key[0], s.key[1] + dx, s.key[2] + dy)
        tile = tiles.get(key)
        if tile is None:
            continue
        for label in tile.labels:
            if label.osm_id != s.osm_id:
                labels += drawn(label.geometry, key, SIMPLIFY_LABELS)
        for building in tile.models[0] if tile.models else []:
            models += drawn(building.geometry, key, SIMPLIFY_MODELS)
    return labels, models


def suggestion_id(s: Suggestion, version: str) -> str:
    """The id of the finding that the suggestion makes: the same building found again on the same version has the same id."""
    place = s.after if s.action == "add" else s.before
    return finding_id(version, s.kind, s.key[0], s.osm_id, None if place is None else to_lonlat(place, s.key))


def to_finding(s: Suggestion, tiles: Mapping[Key, AuditTile], version: str, extra: Mapping[str, JsonValue]) -> Finding:
    """The finding that reviewers see."""
    before = None if s.before is None else to_lonlat(s.before, s.key)
    after = None if s.after is None else to_lonlat(s.after, s.key)
    labels, models = context(s, tiles)
    return Finding(
        id=suggestion_id(s, version),
        kind=s.kind,
        action=s.action,
        project=s.key[0],
        tile_x=s.key[1],
        tile_y=s.key[2],
        osm_id=s.osm_id,
        before_wkt=None if before is None else wkt(before),
        after_wkt=None if after is None else wkt(after),
        source_version=version,
        score=round(s.score, 4),
        data={**extra, **s.data},
        labels_wkt=labels,
        models_wkt=models,
    )
