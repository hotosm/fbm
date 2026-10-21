"""Python mirror of rust/src/instances.rs: the vector watershed's `instance_map` on the uint8 model maps, bit-exact with the Rust.

Input: the uint8 model maps [4, h, w] (interior, perimeter, vx, vy; value / 255, vectors as (v + 1) / 2).
Output: instance ids [h, w] (0 = background, 1..N), the same as the Rust including the id order.

The Rust ports these steps from numpy + OpenCV; here they are numpy + OpenCV again, under the Rust names (`dilate_square`,
`box5_reflect101`, `connected_components8`, `watershed`). src/inference/postprocess_vector.py `python_instance_map` is the same recipe
for float maps, kept self-contained there for the training pod.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    footprint_interior: float = 0.73  # the Rust defaults (outputs/browser_poc/data/settings.json); postprocess_vector.DEFAULT differs
    footprint_border: float = 0.05
    flow_steps: int = 155
    flow_min_px: float = 12.0
    min_instance_area: int = 25


def prob(v: np.ndarray) -> np.ndarray:
    """numpy: `maps.astype(np.float32) / 255`"""
    return v.astype(np.float32) / np.float32(255)


def step_table() -> np.ndarray:
    """[65536, 2] the unit step (dx / norm, dy / norm) for each (vx, vy) uint8 pair (index vx << 8 | vy), in float32: d = v * 2 - 1;
    norm = max(hypot(dx, dy), 1e-6); hypot in f64, rounded once to f32."""
    v = prob(np.arange(256, dtype=np.uint8)) * np.float32(2) - np.float32(1)
    dx, dy = np.repeat(v, 256), np.tile(v, 256)
    h = np.sqrt(dx.astype(np.float64) ** 2 + dy.astype(np.float64) ** 2).astype(np.float32)
    norm = np.maximum(h, np.float32(1e-6))
    return np.stack([dx / norm, dy / norm], axis=1)


def ws_gray(v: np.ndarray) -> np.ndarray:
    """`((1.0 - clip(interior, 0, 1)) * 255).astype(np.uint8)` in float32"""
    return ((np.float32(1) - np.clip(prob(v), 0, 1)) * np.float32(255)).astype(np.uint8)


class Scratch:
    def __init__(self):
        self.table = step_table()


def instance_map(maps: np.ndarray, h: int, w: int, s: Settings, scratch: Scratch) -> np.ndarray:
    assert maps.shape == (4, h, w)
    interior, boundary, vxm, vym = maps[0], maps[1], maps[2], maps[3]
    out = np.zeros((h, w), np.int32)

    # footprint = interior > t; footprint |= (boundary > b) & dilate(footprint, 3x3, iterations=2)  (= a 5x5 square)
    core = prob(interior) > np.float32(s.footprint_interior)
    near = dilate_square(core, 2)
    footprint = core | ((prob(boundary) > np.float32(s.footprint_border)) & near)
    ys, xs = np.nonzero(footprint)  # np.nonzero order
    if not len(ys):
        return out

    # follow the vectors: per pixel, flow_steps steps of the unit vector at the pixel the position rounds to
    step = scratch.table[(vxm.astype(np.intp) << 8) | vym].reshape(h * w, 2)
    step_x, step_y = np.ascontiguousarray(step[:, 0]), np.ascontiguousarray(step[:, 1])
    hm, wm = np.float32(h - 1), np.float32(w - 1)

    def at(y: np.ndarray, x: np.ndarray) -> np.ndarray:  # the pixel y * w + x; np.rint is round half to even, as round_ties_even
        return np.clip(np.rint(y), 0, hm).astype(np.intp) * w + np.clip(np.rint(x), 0, wm).astype(np.intp)

    py, px = ys.astype(np.float32), xs.astype(np.float32)
    for _ in range(s.flow_steps):
        i = at(py, px)
        px += step_x.take(i)
        py += step_y.take(i)
    ey, ex = np.divmod(at(py, px), w)

    # np.add.at end counts of the paths that end inside the footprint; 5x5 unnormalised boxFilter (BORDER_REFLECT_101)
    ended = footprint[ey, ex]
    ends = np.zeros((h, w), np.uint32)
    np.add.at(ends, (ey[ended], ex[ended]), 1)
    density = box5_reflect101(ends)
    seeds = density.astype(np.float32) >= np.float32(s.flow_min_px)
    ncomp, centres = connected_components8(seeds)
    if ncomp == 0:
        return out

    # markers: 1 background, 0 unknown, 2.. a centre
    markers = np.ones((h, w), np.int32)
    markers[ys, xs] = np.where(ended, centres[ey, ex] + 1, 0)
    markers[(markers == 1) & footprint] = 0
    watershed(ws_gray(interior), markers)
    # -1 pixels take the max of their 3x3 cross (cv2.dilate on the float markers; the border does not count)
    pad = np.pad(markers, 1, constant_values=np.iinfo(np.int32).min)
    cross = np.maximum.reduce([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:], markers])
    filled = np.where(markers == -1, cross, markers)
    out = np.where((filled >= 2) & footprint, filled - 1, 0).astype(np.int32)
    # keep instances >= min_instance_area px, renumbered 1.. in id order
    counts = np.bincount(out.ravel())
    keep = (counts > 0) & (counts >= s.min_instance_area)
    keep[0] = False
    renumber = np.zeros(len(counts), np.int32)
    renumber[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    return renumber[out]


def dilate_square(m: np.ndarray, r: int) -> np.ndarray:
    """binary dilation by a (2r+1) square, pixels outside the image do not count (cv2.dilate's default border)"""
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def box5_reflect101(v: np.ndarray) -> np.ndarray:
    """cv2.boxFilter(ends, -1, (5, 5), normalize=False) with BORDER_REFLECT_101; integer counts, so exact in float32"""
    return np.rint(cv2.boxFilter(v.astype(np.float32), -1, (5, 5), normalize=False, borderType=cv2.BORDER_REFLECT_101)).astype(np.uint32)


def connected_components8(m: np.ndarray) -> tuple[int, np.ndarray]:
    """cv2.connectedComponents (connectivity 8): (number of components, labels)"""
    n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8, ltype=cv2.CV_32S)
    return n - 1, lab


def watershed(img: np.ndarray, mask: np.ndarray) -> None:
    """cv2.watershed on a gray image (as BGR with equal channels), in place: -1 where two labels meet and on the image border"""
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), mask)
