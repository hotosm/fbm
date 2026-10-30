"""Break the labels of a tile on purpose, one kind of problem at a time, and say where.

    shift          one label moves 1 to 10 px
    ghost          one label is deleted
    hallucination  a building-shaped label is added where no model sees a building
    shedding       one label is cut into two or three pieces
    merging        two labels that lie next to each other become one
    geometry       one label covers only part of its building (0.3 to 0.85 of the area), or too much (1.25 to 2.5 times the area)

`corrupt` returns the changed tile and the `Injection`: its kind and the region of the tile where the problem is. The models'
buildings never change, so a detector sees the problem as the models see the buildings and the labels differ.
"""

# pyright: basic
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import split

from pipeline.steps.audit.common import A_MIN, AuditTile, Shape, union

EDGE = 3.0  # px: a label this close to the tile border is not used (it may be cut by it)
FAKE_ID = -1  # osm ids of what is added: -1, -2, ...


@dataclass(frozen=True)
class Injection:
    kind: str
    region: BaseGeometry  # px of the tile
    detail: dict[str, float | str] = field(default_factory=dict[str, float | str])


def _inside(g: BaseGeometry) -> bool:
    minx, miny, maxx, maxy = g.bounds
    return minx >= EDGE and miny >= EDGE and maxx <= 256 - EDGE and maxy <= 256 - EDGE


def _usable(tile: AuditTile, minimum: float = 80.0) -> list[int]:
    return [i for i, s in enumerate(tile.labels) if s.area >= minimum and not s.clipped and _inside(s.geometry)]


def _replace(tile: AuditTile, drop: list[int], add: list[Shape]) -> AuditTile:
    kept = [s for i, s in enumerate(tile.labels) if i not in drop]
    return replace(tile, labels=[*kept, *add])


def _clean(g: BaseGeometry) -> BaseGeometry:
    parts = [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type == "Polygon" and p.area > 0]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def shift(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile)
    if not usable:
        return None
    i = int(rng.choice(usable))
    magnitude, angle = rng.uniform(1, 10), rng.uniform(0, 2 * np.pi)
    dx, dy = magnitude * np.cos(angle), magnitude * np.sin(angle)
    old = tile.labels[i]
    moved = Shape(shapely.affinity.translate(old.geometry, dx, dy), old.clipped, 1.0, old.osm_id)
    return _replace(tile, [i], [moved]), Injection(
        "shift", old.geometry.union(moved.geometry), {"dx": float(dx), "dy": float(dy), "severity": float(magnitude)}
    )


def ghost(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile)
    if not usable:
        return None
    i = int(rng.choice(usable))
    return _replace(tile, [i], []), Injection("ghost", tile.labels[i].geometry, {"severity": tile.labels[i].area})


def hallucination(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile)
    if not usable:
        return None
    blocked = union([*tile.labels, *(s for model in tile.models for s in model)]).buffer(4)
    shape = tile.labels[int(rng.choice(usable))].geometry
    for _ in range(60):
        turned = shapely.affinity.rotate(shape, rng.uniform(0, 360), origin="centroid")
        c = turned.centroid
        x, y = rng.uniform(10, 246), rng.uniform(10, 246)
        placed = shapely.affinity.translate(turned, x - c.x, y - c.y)
        if _inside(placed) and not placed.intersects(blocked):
            return _replace(tile, [], [Shape(placed, False, 1.0, FAKE_ID)]), Injection(
                "hallucination", placed, {"severity": float(placed.area)}
            )
    return None


def shedding(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile, 200.0)
    if not usable:
        return None
    i = int(rng.choice(usable))
    old = tile.labels[i]
    c = old.geometry.centroid
    for _ in range(20):
        angle = rng.uniform(0, np.pi)
        lines = [
            LineString([(c.x - 200 * np.cos(a), c.y - 200 * np.sin(a)), (c.x + 200 * np.cos(a), c.y + 200 * np.sin(a))])
            for a in (angle, angle + np.pi / 3)[: int(rng.integers(1, 3))]
        ]
        pieces = [old.geometry]
        for line in lines:
            pieces = [p for g in pieces for p in split(g, line).geoms]
        pieces = [_clean(p.buffer(-0.5)) if rng.random() < 0.5 else p for p in pieces]
        pieces = [p for p in pieces if p.area >= 0.12 * old.area]
        if len(pieces) >= 2:
            ids = [old.osm_id, *(FAKE_ID - k for k in range(len(pieces) - 1))]
            return _replace(tile, [i], [Shape(p, False, 1.0, ids[k]) for k, p in enumerate(pieces)]), Injection(
                "shedding", old.geometry, {"pieces": float(len(pieces)), "severity": float(min(p.area for p in pieces) / old.area)}
            )
    return None


def merging(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile, 60.0)
    pairs = [(i, j) for i in usable for j in usable if i < j and 0 <= tile.labels[i].geometry.distance(tile.labels[j].geometry) <= 6]
    if not pairs:
        return None
    i, j = pairs[int(rng.integers(len(pairs)))]
    a, b = tile.labels[i], tile.labels[j]
    r = a.geometry.distance(b.geometry) / 2 + 0.6
    merged = _clean(shapely.union_all([a.geometry, b.geometry]).buffer(r).buffer(-r))
    if merged.geom_type != "Polygon":
        return None
    return _replace(tile, [i, j], [Shape(merged, False, 1.0, a.osm_id)]), Injection(
        "merging", merged, {"severity": float(a.geometry.distance(b.geometry))}
    )


def _part(g: BaseGeometry, share: float, rng: np.random.Generator) -> BaseGeometry:
    """The part of `g` on one side of a line at a random angle, of about `share` of its area."""
    angle = rng.uniform(0, 360)
    c = g.centroid
    low, high = -60.0, 60.0
    kept = g
    for _ in range(30):  # move the line until the part has the share
        offset = (low + high) / 2
        half = shapely.affinity.translate(shapely.affinity.rotate(shapely.box(-300, offset, 300, 300), angle, origin=(0, 0)), c.x, c.y)
        kept = g.intersection(half)
        if kept.area / g.area > share:
            low = offset
        else:
            high = offset
    return _clean(kept)


def geometry(tile: AuditTile, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    usable = _usable(tile, 120.0)
    if not usable:
        return None
    i = int(rng.choice(usable))
    old = tile.labels[i]
    variant = str(rng.choice(["part", "grow"]))
    if variant == "part":
        new = _part(old.geometry, rng.uniform(0.3, 0.85), rng)
    else:
        new = shapely.affinity.scale(old.geometry, *(np.sqrt(rng.uniform(1.25, 2.5)),) * 2, origin="centroid")
    if new.is_empty or new.geom_type != "Polygon" or new.area < A_MIN:
        return None
    ratio = new.area / old.area
    return _replace(tile, [i], [Shape(new, False, 1.0, old.osm_id)]), Injection(
        "geometry", old.geometry.union(new), {"variant": variant, "ratio": float(ratio), "severity": float(abs(ratio - 1))}
    )


CORRUPTIONS = {
    "shift": shift,
    "ghost": ghost,
    "hallucination": hallucination,
    "shedding": shedding,
    "merging": merging,
    "geometry": geometry,
}


def corrupt(tile: AuditTile, kind: str, rng: np.random.Generator) -> tuple[AuditTile, Injection] | None:
    """`tile` with one problem of `kind`, or None when the tile has no place for it."""
    return CORRUPTIONS[kind](tile, rng)
