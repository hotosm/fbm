"""Model maps -> building instances for the models that predict a vector towards the building centre instead of contact dams.

The vector maps are the x and y of a unit vector from each building pixel towards its building's centre (the
point farthest from the outline), stored as (v + 1) / 2. Besides them a decoder predicts the interior, and the perimeter (every
model before v1.1-b) or not: without it the building domain is the interior alone. Every building pixel follows the vectors for `flow_steps` steps,
as in Cellpose; where at least `flow_min_px` pixels end close together is a building, and each pixel belongs to the
building its path ends in. Self-contained (numpy and opencv), because the training worker is copied to the pod next to it.
"""

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

REFERENCE_GRID = 512  # px of the maps that the defaults are set for


@dataclass(frozen=True)
class Settings:
    # the defaults are about where the weighted sweeps of the v0.3 models ended (ViT-S 0.83 / 0.05 / 162 / 12, ViT-B 0.83 / 0.05 / 101 / 12);
    # the v0.2-vector model was published with 0.28 / 0.30 / 60 / 12
    footprint_interior: float = 0.83  # interior probability that already counts as building
    footprint_border: float = 0.05  # perimeter probability that counts as building when it touches the interior
    flow_steps: int = 130  # px a pixel may travel along the vectors (one per step)
    flow_min_px: int = 12  # pixels whose paths end in the same place that make a building
    min_instance_area: int = 25  # px, smaller instances must pass the gate below (which nothing under small_min_area passes)
    # the small-piece gate (fAIr-models' outlines.gate; chosen for v1.0 on train tiles, with min_instance_area 300 it gave held-out val
    # PQ 0.545 against 0.538 for a plain min area): an instance under min_instance_area is kept only if it has at least small_min_area
    # px, its highest interior probability reaches small_max_interior and the mean interior probability of its 1 px ring is at most
    # small_ring_interior. small_max_interior above 1 turns it off
    small_min_area: int = 50
    small_max_interior: float = 0.98
    small_ring_interior: float = 0.2
    # the keep rule (a logistic regression that the training's sweep fits on training tiles, see hot_worker.tune.fit_keep_rule): an instance of
    # min_instance_area up to keep_max_area px is kept only if keep_bias + the weights . piece_features (ring mean interior, highest
    # interior, mean interior, mean vector length, mean perimeter) >= 0. keep_max_area 0 turns it off
    keep_max_area: int = 0
    keep_bias: float = 0.0
    keep_ring: float = 0.0
    keep_max: float = 0.0
    keep_mean: float = 0.0
    keep_vector: float = 0.0
    keep_perimeter: float = 0.0

    def keep_weights(self) -> NDArray[np.float64]:
        """The keep rule's weights in the order of piece_features' columns."""
        return np.array([self.keep_ring, self.keep_max, self.keep_mean, self.keep_vector, self.keep_perimeter])

    def scaled(self, grid: int, reference: int = REFERENCE_GRID) -> Self:
        """The settings that are lengths or areas in px, set for maps of `reference` px (the 512 px of the earlier models), for a grid x grid map: the same distances on the ground."""
        f = grid / reference
        return replace(
            self,
            flow_steps=max(1, round(self.flow_steps * f)),
            flow_min_px=max(1, round(self.flow_min_px * f * f)),
            min_instance_area=max(1, round(self.min_instance_area * f * f)),
            small_min_area=max(1, round(self.small_min_area * f * f)),
            keep_max_area=round(self.keep_max_area * f * f),  # 0 (off) stays 0
        )

    @classmethod
    def from_pairs(cls, pairs: Iterable[str], base: Self | None = None) -> Self:
        """`base` (the defaults) with the settings given as `NAME=VALUE` (any case), each cast to the type of the setting."""
        base, known = base or cls(), {f.name: f.type for f in fields(cls)}
        given = {k.strip().lower(): v for k, v in (pair.split("=") for pair in pairs)}
        if unknown := given.keys() - known.keys():
            raise ValueError(f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
        return replace(base, **{k: type(getattr(base, k))(v) for k, v in given.items()})


DEFAULT = Settings()
TUNABLE = ("footprint_interior", "footprint_border", "flow_steps", "flow_min_px", "min_instance_area")  # what the training's sweep moves
TUNABLE_WITHOUT_BORDER = tuple(name for name in TUNABLE if name != "footprint_border")  # the same, for a decoder without the perimeter map


def instance_map(interior: np.ndarray, boundary: np.ndarray | None, vectors: np.ndarray, settings: Settings = DEFAULT) -> np.ndarray:
    """Instance ids (1..N, 0 = background) of the buildings in a tile's probability maps, [H, W] int32. `vectors` is [2, H, W]; `boundary`
    is None for a decoder without the perimeter map, whose building domain is then the interior alone (footprint_border does nothing)."""
    interior = np.asarray(interior, np.float32)
    h, w = interior.shape
    out = np.zeros((h, w), np.int32)
    # the building domain: interior, and perimeter attached to it
    core = interior > settings.footprint_interior
    footprint = core
    if boundary is not None:
        near = cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        footprint = core | ((np.asarray(boundary, np.float32) > settings.footprint_border) & near)
    ys, xs = np.nonzero(footprint)
    if not len(ys):
        return out
    d = np.asarray(vectors, np.float32) * 2 - 1
    d64 = d.astype(np.float64)
    norm = np.maximum(np.sqrt(d64[0] ** 2 + d64[1] ** 2).astype(np.float32), np.float32(1e-6))
    step_x, step_y = (d / norm).reshape(2, -1)
    step = (step_x + 1j * step_y).astype(np.complex64)  # x + iy as float32 pairs: one gather per step instead of two

    def at(z: NDArray[np.complex64]) -> NDArray[np.intp]:  # the pixel a position x + iy falls in, as a flat index
        y, x = np.rint(np.imag(z)), np.rint(np.real(z))
        return np.clip(y, 0, h - 1).astype(np.intp) * w + np.clip(x, 0, w - 1).astype(np.intp)

    p = (xs + 1j * ys).astype(np.complex64)
    for _ in range(settings.flow_steps):  # each pixel moves one pixel along the vector where it is
        p += step.take(at(p))
    # the ends: where enough paths end close together (within a pixel or two) is the centre of a building. A path that ends
    # outside the domain got stuck (the straight line to the centre of an L-shaped or cut building leaves it): it is no evidence
    ey, ex = np.divmod(at(p), w)
    ended = footprint[ey, ex]
    ends = np.zeros((h, w), np.float32)
    np.add.at(ends, (ey[ended], ex[ended]), 1)
    density = cv2.boxFilter(ends, -1, (5, 5), normalize=False)
    n, centres = cv2.connectedComponents((density >= settings.flow_min_px).astype(np.uint8))
    if n <= 1:
        return out
    # each pixel takes the centre its path ended in; the stuck ones are flooded from their neighbours within the domain
    markers = np.ones((h, w), np.int32)  # 1 background, 0 unknown, 2.. a centre
    markers[ys, xs] = np.where(ended & (centres[ey, ex] > 0), centres[ey, ex] + 1, 0)
    gray = ((1 - np.clip(interior, 0, 1)) * 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), markers)
    cross = cv2.dilate(markers.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    markers = np.where(markers == -1, cross.astype(np.int32), markers)  # the watershed lines join their neighbour
    out = np.where((markers >= 2) & footprint, markers - 1, 0)
    # instances of at least min_instance_area px, and the smaller ones that pass the gate, numbered from 1
    counts = np.bincount(out.ravel())
    keep = counts >= max(settings.min_instance_area, 1)
    keep[0] = False
    if settings.small_max_interior <= 1:
        gate(out, interior, counts, keep, settings)
    if settings.keep_max_area > 0:
        doubtful = np.nonzero(keep & (counts < settings.keep_max_area))[0]
        if len(doubtful):
            features = piece_features(out, interior, None if boundary is None else np.asarray(boundary, np.float32), d, doubtful)
            keep[doubtful] = settings.keep_bias + features @ settings.keep_weights() >= 0
    renumber = np.zeros(len(counts), np.int32)
    renumber[keep] = np.arange(1, int(keep.sum()) + 1)
    return renumber[out]


KEEP_FEATURES = ("ring", "max", "mean", "vector", "perimeter")  # the columns of piece_features, and the keep_* weights of Settings


def piece_features(
    labels: np.ndarray, interior: np.ndarray, boundary: np.ndarray | None, d: np.ndarray, ids: np.ndarray
) -> NDArray[np.float64]:
    """(len(ids), 5) features of the instances `ids` of `labels`, the columns of KEEP_FEATURES: the mean interior probability of the 8-connected
    1 px outer ring (clipped to the map, other instances included; 0 without one), the highest and the mean interior probability, the mean
    length of the vector (`d`, [2, H, W], in -1..1) and the mean perimeter probability inside the instance (0 without a perimeter map: a
    constant column, which the keep rule's fit gives the weight 0)."""
    h, w = labels.shape
    out = np.zeros((len(ids), len(KEEP_FEATURES)))
    ys, xs = np.nonzero(labels)  # the bounding box of each instance
    of = labels[ys, xs]
    top = int(labels.max()) + 1
    y0, x0 = np.full(top, h), np.full(top, w)
    y1, x1 = np.zeros(top, np.intp), np.zeros(top, np.intp)
    np.minimum.at(y0, of, ys)
    np.maximum.at(y1, of, ys)
    np.minimum.at(x0, of, xs)
    np.maximum.at(x1, of, xs)
    length = np.sqrt(d[0].astype(np.float64) ** 2 + d[1].astype(np.float64) ** 2)
    square = np.ones((3, 3), np.uint8)
    for row, i in enumerate(ids):
        a, b, c, e = max(y0[i] - 1, 0), min(y1[i] + 2, h), max(x0[i] - 1, 0), min(x1[i] + 2, w)  # grown by 1 px
        me = labels[a:b, c:e] == i
        around = (cv2.dilate(me.astype(np.uint8), square) > 0) & ~me
        p = interior[a:b, c:e]
        inside = p[me]
        out[row] = (
            float(p[around].mean()) if around.any() else 0.0,
            float(inside.max()),
            float(inside.mean()),
            float(length[a:b, c:e][me].mean()),
            0.0 if boundary is None else float(boundary[a:b, c:e][me].mean()),
        )
    return out


def gate(labels: np.ndarray, interior: np.ndarray, counts: np.ndarray, keep: np.ndarray, settings: Settings) -> None:
    """Sets `keep` for the instances under `min_instance_area` that pass the small-piece gate: at least `small_min_area` px, a
    highest interior probability of at least `small_max_interior`, and an 8-connected 1 px outer ring (clipped to the map, other
    instances included) whose mean interior probability is at most `small_ring_interior`. All features come from the unfiltered
    `labels`, so the order doesn't matter."""
    h, w = labels.shape
    todo = np.nonzero(~keep & (counts >= max(settings.small_min_area, 1)))[0]
    todo = todo[todo > 0]
    if not len(todo):
        return
    ys, xs = np.nonzero(labels)  # the bounding box of each instance
    of = labels[ys, xs]
    y0, x0 = np.full(len(counts), h), np.full(len(counts), w)
    y1, x1 = np.zeros(len(counts), np.intp), np.zeros(len(counts), np.intp)
    np.minimum.at(y0, of, ys)
    np.maximum.at(y1, of, ys)
    np.minimum.at(x0, of, xs)
    np.maximum.at(x1, of, xs)
    square = np.ones((3, 3), np.uint8)
    for i in todo:
        a, b, c, d = max(y0[i] - 1, 0), min(y1[i] + 2, h), max(x0[i] - 1, 0), min(x1[i] + 2, w)  # grown by 1 px
        me = labels[a:b, c:d] == i
        around = (cv2.dilate(me.astype(np.uint8), square) > 0) & ~me
        p = interior[a:b, c:d]
        ring = float(p[around].mean()) if around.any() else 0.0
        keep[i] = bool(p[me].max() >= settings.small_max_interior and ring <= settings.small_ring_interior)
