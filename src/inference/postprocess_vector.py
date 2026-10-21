"""Model maps -> building instances for the models that predict a vector towards the building centre instead of contact dams.

The third and fourth maps are the x and y of a unit vector from each building pixel towards its building's centre (the
point farthest from the outline), stored as (v + 1) / 2. Every building pixel follows the vectors for `flow_steps` steps,
as in Cellpose; where at least `flow_min_px` pixels end close together is a building, and each pixel belongs to the
building its path ends in. Self-contained (numpy and opencv), because the training worker is copied to the pod next to it. Where
`hotpost_py` (the postprocessing: rust/ or its Python mirror, src/hotpost_py) is there, `instance_map` runs that instead, for the maps
that are 8-bit (value / 255), as the pipeline's and the benchmark's are: the Rust gives the same instances on those (400/400 benchmark
tiles), about 4x faster.
"""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields, replace
from typing import Self

import cv2
import numpy as np

try:
    from hotpost_py import hotpost  # rust/ (or its Python mirror); not on the training pod, which has only this file
except ImportError:
    hotpost = None

_K3 = np.ones((3, 3), np.uint8)


@dataclass(frozen=True)
class Settings:
    # the defaults are about where the weighted sweeps of the v0.3 models ended (ViT-S 0.83 / 0.05 / 162 / 12, ViT-B 0.83 / 0.05 / 101 / 12);
    # the v0.2-vector model was published with 0.28 / 0.30 / 60 / 12
    footprint_interior: float = 0.83  # interior probability that already counts as building
    footprint_border: float = 0.05  # perimeter probability that counts as building when it touches the interior
    flow_steps: int = 130  # px a pixel may travel along the vectors (one per step)
    flow_min_px: int = 12  # pixels whose paths end in the same place that make a building
    min_instance_area: int = 25  # px, smaller instances are dropped

    @classmethod
    def from_pairs(cls, pairs: Iterable[str], base: Self | None = None) -> Self:
        """`base` (the defaults) with the settings given as `NAME=VALUE` (any case), each cast to the type of the setting."""
        base, known = base or cls(), {f.name: f.type for f in fields(cls)}
        given = {k.strip().lower(): v for k, v in (pair.split("=") for pair in pairs)}
        if unknown := given.keys() - known.keys():
            raise ValueError(f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
        return replace(base, **{k: type(getattr(base, k))(v) for k, v in given.items()})


DEFAULT = Settings()
TUNABLE = ("footprint_interior", "footprint_border", "flow_steps", "flow_min_px")  # what the training's sweep moves


def instance_map(interior: np.ndarray, boundary: np.ndarray, vectors: np.ndarray, settings: Settings = Settings()) -> np.ndarray:
    """Instance ids (1..N, 0 = background) of the buildings in a tile's probability maps, [H, W] int32. `vectors` is [2, H, W].
    In `hotpost` where it can be (hotpost_py importable, square 8-bit maps), else `python_instance_map`."""
    if hotpost is not None and (maps := _as_uint8(interior, boundary, vectors)) is not None:
        return hotpost.instance_map(maps, asdict(settings))
    return python_instance_map(interior, boundary, vectors, settings)


def _as_uint8(interior: np.ndarray, boundary: np.ndarray, vectors: np.ndarray) -> np.ndarray | None:
    """The maps as uint8 [4, H, W] if that loses nothing (each value is exactly some v / 255 in float32) and they are square, else None."""
    if interior.shape[0] != interior.shape[1]:
        return None
    maps = np.concatenate([interior[None], boundary[None], vectors]).astype(np.float32, copy=False)
    q = np.rint(np.clip(maps, 0, 1) * 255).astype(np.uint8)
    return q if np.array_equal(q.astype(np.float32) / np.float32(255), maps) else None


def python_instance_map(interior: np.ndarray, boundary: np.ndarray, vectors: np.ndarray, settings: Settings = Settings()) -> np.ndarray:
    """`instance_map` in numpy and opencv, for any float maps: the reference, and what the training pod runs."""
    # the building domain: interior, and perimeter attached to it
    footprint = interior > settings.footprint_interior
    footprint |= (boundary > settings.footprint_border) & (cv2.dilate(footprint.astype(np.uint8), _K3, iterations=2) > 0)
    ys, xs = np.nonzero(footprint)
    if not len(ys):
        return np.zeros(interior.shape, np.int32)
    h, w = interior.shape
    vx, vy = vectors[0] * 2 - 1, vectors[1] * 2 - 1
    py, px = ys.astype(np.float32), xs.astype(np.float32)

    def at(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # the pixel a position falls in
        return np.clip(np.rint(y), 0, h - 1).astype(np.intp), np.clip(np.rint(x), 0, w - 1).astype(np.intp)

    for _ in range(settings.flow_steps):  # each pixel moves one pixel along the vector where it is
        iy, ix = at(py, px)
        dx, dy = vx[iy, ix], vy[iy, ix]
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        px, py = px + dx / norm, py + dy / norm
    # the ends: where enough paths end close together (within a pixel or two) is the centre of a building. A path that ends
    # outside the domain got stuck (the straight line to the centre of an L-shaped or cut building leaves it): it is no evidence
    ey, ex = at(py, px)
    ended = footprint[ey, ex]
    ends = np.zeros((h, w), np.float32)
    np.add.at(ends, (ey[ended], ex[ended]), 1)
    density = cv2.boxFilter(ends, -1, (5, 5), normalize=False)
    n, centres = cv2.connectedComponents((density >= settings.flow_min_px).astype(np.uint8))
    if n <= 1:
        return np.zeros(interior.shape, np.int32)
    # each pixel takes the centre its path ended in; the stuck ones are flooded from their neighbours within the domain
    markers = np.ones((h, w), np.int32)  # 1 = background
    markers[ys, xs] = np.where(ended, centres[ey, ex] + 1, 0)  # 0 = unknown, 2.. = a centre
    markers[(markers == 1) & footprint] = 0
    cv2.watershed(cv2.cvtColor(((1.0 - np.clip(interior, 0.0, 1.0)) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)
    markers[markers == -1] = cv2.dilate(markers.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(np.int32)[markers == -1]
    out = np.where(markers >= 2, markers - 1, 0).astype(np.int32)
    out[~footprint] = 0
    # instances of at least min_instance_area px, numbered from 1
    ids, counts = np.unique(out[out > 0], return_counts=True)
    keep = ids[counts >= settings.min_instance_area]
    renumber = np.zeros(out.max() + 1, np.int32)
    renumber[keep] = np.arange(1, len(keep) + 1)
    return renumber[out]
