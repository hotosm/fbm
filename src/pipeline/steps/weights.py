"""From the issues the audit found on a tile to the areas that training down-weights (`pipeline.ignore`).

An issue says that the labels in its area are unreliable with probability p (the calibrated confidence, `calibrate`). What that costs
the training depends on the kind of issue and on the loss: `LIFT` is how many times larger the loss of the model is around an issue
of that kind than around a label with none (`scripts/loss_correlation.py`, 1,407 tiles, the interior, border and vector loss). Where the lift is
L, the loss there is mostly the label's fault if L is large, so the pixel's weight is (1 - p) + p / L: all of it where the label is
right, 1 / L of it where it is wrong, the loss then being about that of an area with no issue. A loss with a lift of 1 or less
is left alone. Areas that overlap multiply.

Three limits keep this from taking too much away, the lifts being measured on the model that found some of the issues:
- only the issues with a raw score of `MIN_RAW` or more count: below it the audit is unsure (the reviews found 79% of them unreliable at 0.5);
- no area weighs less than `FLOOR` in any loss;
- no more than `TILE_CAP` of a tile's pixels is taken away in any loss: past that the weights of the tile are moved towards 1.
"""

# pyright: basic
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Key
from pipeline.ignore import CHANNELS, Area
from pipeline.tile import SIZE

from .common import Issue, raster, to_lonlat

LIFT: dict[str, tuple[float, ...]] = {  # interior, border, vector; measured on the tiles of v1.0 with the v0.4.1 model, areas widened by 8 px
    "ghost": (5.54, 0.97, 0.93),
    "shift": (3.12, 1.80, 2.04),
    "shedding": (1.02, 0.83, 1.64),
    "merging": (0.90, 0.82, 1.63),
    "geometry": (1.46, 0.95, 1.49),
}
assert all(len(lift) == len(CHANNELS) for lift in LIFT.values())
UNMEASURED = (1.0,) * len(CHANNELS)  # a kind whose lift is not measured (the review's square, far, replace, rotate, ...) is not down-weighted
MIN_RAW = 0.5
FLOOR = 0.2
TILE_CAP = 0.5
SIMPLIFY = 1.0  # px: tolerance of the stored outline
TILE = box(0, 0, SIZE, SIZE)


def channel_weights(kind: str, p: float) -> tuple[float, ...]:
    """The share of a pixel's loss, in each loss, that counts in an area of this kind that is unreliable with probability p."""
    return tuple(max(FLOOR, (1 - p) + p / max(lift, 1.0)) for lift in LIFT.get(kind, UNMEASURED))


@dataclass(frozen=True)
class Piece:
    geometry: BaseGeometry  # px of the tile
    kind: str
    p: float
    weights: tuple[float, ...]


def pieces(issues: Sequence[Issue]) -> list[Piece]:
    """The polygons of the issues that count, each with its weights."""
    out: list[Piece] = []
    for issue in issues:
        weights = channel_weights(issue.kind, issue.confidence)
        if issue.detail["raw"] < MIN_RAW or min(weights) >= 1.0:
            continue
        inside = shapely.simplify(issue.area.intersection(TILE), SIMPLIFY)
        out += [Piece(part, issue.kind, issue.confidence, weights) for part in shapely.get_parts(inside) if part.geom_type == "Polygon" and part.area > 0]
    return out


def taken(found: Sequence[Piece]) -> np.ndarray:
    """The share of the tile's pixels that is taken away in each loss, by the pieces together."""
    left = np.ones((len(CHANNELS), SIZE, SIZE), np.float32)
    for piece in found:
        left[:, raster(piece.geometry, 0, 0, SIZE, SIZE) > 0] *= np.asarray(piece.weights, np.float32)[:, None]
    return (1 - left).mean((1, 2))


def capped(found: Sequence[Piece]) -> list[Piece]:
    """`found` with the weights moved towards 1 by the factor that brings the largest share taken away down to `TILE_CAP`."""
    most = float(taken(found).max()) if found else 0.0
    if most <= TILE_CAP:
        return list(found)
    keep = TILE_CAP / most
    return [Piece(p.geometry, p.kind, p.p, tuple(1 - keep * (1 - w) for w in p.weights)) for p in found]


def tile_areas(key: Key, issues: Sequence[Issue]) -> list[Area]:
    """The areas to store for the issues of tile `key` (px of the tile in, lon/lat out)."""
    return [Area(shapely.to_wkb(to_lonlat(p.geometry, key)), p.kind, p.p, p.weights) for p in capped(pieces(issues))]
