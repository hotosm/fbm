"""Model maps -> building instances, the marker-controlled watershed of dinov3-hot's asymmetric-loss branch.

From `postprocess_watershed_smoothed` in dinov3-hot (`run.py` on lundai/feat/asymmetric-loss), with the thresholds the model
card recommends. Seeds are the interior probability above INTERIOR_THRESH, cut apart where the contact dams are, so that
buildings that touch start as separate seeds. They are flooded over a surface made of the inverted interior probability plus
the perimeter and (strongly weighted) contact maps, within the building domain, so seeds meet along the dams. A one pixel seam
where two instances meet is given to the nearer instance.

With THIRD = "vector" the third map is two: the x and y of a unit vector from each building pixel towards its building's
centre (the point farthest from the outline), stored as (v + 1) / 2. Every building pixel follows the vectors for
FLOW_STEPS steps, as in Cellpose; where at least FLOW_MIN_PX pixels end close together is a building, and each pixel
belongs to the building its path ends in.
"""

import cv2
import numpy as np
import rasterio
import shapely
from shapely.geometry.base import BaseGeometry
from rasterio.features import shapes

INTERIOR_THRESH = 0.55
CONTACT_THRESH = 0.35
MIN_INSTANCE_AREA = 25  # px
FOOTPRINT_INTERIOR = 0.28  # interior probability that already counts as building
FOOTPRINT_BORDER = 0.30  # perimeter probability that counts as building when it touches a seed
FOOTPRINT_CONTACT = 0.20  # a contact dam is building territory, never background
SEAM_WEIGHT = 2.5  # how much more the contact map weighs than the perimeter when flooding
THIRD = "contact"  # what the third map is: "contact" (dams between buildings) or "vector" (two maps, the direction to the building centre)
FLOW_STEPS = 60  # px a pixel may travel along the vectors (one per step)
FLOW_MIN_PX = 12  # pixels whose paths end in the same place that make a building
_K3 = np.ones((3, 3), np.uint8)


def instance_map(interior: np.ndarray, boundary: np.ndarray, third: np.ndarray) -> np.ndarray:
    """Instance ids (1..N, 0 = background) of the buildings in a tile's probability maps, [H, W] int32. The third map is the
    contact dams, or for THIRD = "vector" the two vector maps [2, H, W]."""
    if THIRD == "vector":
        return _from_vectors(interior, boundary, third)
    contact = third
    # 1. seeds: the interior, cut where a contact dam (dilated by a pixel, so seeds are cleanly disconnected) separates buildings
    seeds = (interior > INTERIOR_THRESH).astype(np.uint8)
    seeds[cv2.dilate((contact > CONTACT_THRESH).astype(np.uint8), _K3) > 0] = 0
    seeds = cv2.morphologyEx(seeds, cv2.MORPH_OPEN, _K3)
    n, markers = cv2.connectedComponents(seeds)
    if n <= 1:
        return np.zeros(interior.shape, np.int32)
    markers = markers + 1  # 0 = unknown, 1 = background, 2.. = instances

    # 2. the building domain: interior, contact dams, and perimeter that is attached to a seed
    footprint = ((interior > FOOTPRINT_INTERIOR) | (contact > FOOTPRINT_CONTACT)).astype(np.uint8)
    near_seed = cv2.dilate(seeds, _K3, iterations=2) > 0
    footprint |= ((boundary > FOOTPRINT_BORDER) & near_seed).astype(np.uint8)
    footprint = np.maximum(footprint, seeds)  # both 0 or 1, so this is an or
    markers[footprint == 0] = 1
    markers[(footprint == 1) & (seeds == 0)] = 0

    # 3. flood the unknown pixels from the seeds; they meet along the dams
    effective_border = np.clip(boundary + SEAM_WEIGHT * contact, 0.0, 1.0)
    surface = np.clip((1.0 - interior) + effective_border, 0.0, 1.0)
    cv2.watershed(cv2.cvtColor((surface * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)

    # 4. instances of at least MIN_INSTANCE_AREA px, numbered from 1
    out = np.zeros(markers.shape, np.int32)
    next_id = 1
    for m in range(2, n + 1):
        pixels = markers == m
        if pixels.sum() >= MIN_INSTANCE_AREA:
            out[pixels] = next_id
            next_id += 1

    # 5. the seam (-1) between instances, inside the domain, goes to the nearest instance
    seam = (markers == -1) & (footprint > 0)
    if seam.any() and out.any():
        grown = cv2.dilate(out.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(np.int32)
        out[seam] = grown[seam]
    return out


def _from_vectors(interior: np.ndarray, boundary: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    # the building domain: interior, and perimeter attached to it
    footprint = interior > FOOTPRINT_INTERIOR
    footprint |= (boundary > FOOTPRINT_BORDER) & (cv2.dilate(footprint.astype(np.uint8), _K3, iterations=2) > 0)
    ys, xs = np.nonzero(footprint)
    if not len(ys):
        return np.zeros(interior.shape, np.int32)
    h, w = interior.shape
    vx, vy = vectors[0] * 2 - 1, vectors[1] * 2 - 1
    py, px = ys.astype(np.float32), xs.astype(np.float32)
    for _ in range(FLOW_STEPS):  # each pixel moves one pixel along the vector where it is
        iy, ix = np.clip(np.rint(py), 0, h - 1).astype(np.intp), np.clip(np.rint(px), 0, w - 1).astype(np.intp)
        dx, dy = vx[iy, ix], vy[iy, ix]
        norm = np.maximum(np.hypot(dx, dy), 1e-6)
        px, py = px + dx / norm, py + dy / norm
    # the ends: where enough paths end close together (within a pixel or two) is the centre of a building. A path that ends
    # outside the domain got stuck (the straight line to the centre of an L-shaped or cut building leaves it): it is no evidence
    ey, ex = np.clip(np.rint(py), 0, h - 1).astype(np.intp), np.clip(np.rint(px), 0, w - 1).astype(np.intp)
    ended = footprint[ey, ex]
    ends = np.zeros((h, w), np.float32)
    np.add.at(ends, (ey[ended], ex[ended]), 1)
    density = cv2.boxFilter(ends, -1, (5, 5), normalize=False)
    n, centres = cv2.connectedComponents((density >= FLOW_MIN_PX).astype(np.uint8))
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
    # instances of at least MIN_INSTANCE_AREA px, numbered from 1
    ids, counts = np.unique(out[out > 0], return_counts=True)
    keep = ids[counts >= MIN_INSTANCE_AREA]
    renumber = np.zeros(out.max() + 1, np.int32)
    renumber[keep] = np.arange(1, len(keep) + 1)
    return renumber[out]


def building_mask(interior: np.ndarray, boundary: np.ndarray, third: np.ndarray) -> np.ndarray:
    """True where the model sees a building: the instances of `instance_map`, as one mask."""
    return instance_map(interior, boundary, third) > 0


def instance_polygons(instances: np.ndarray, transform: "rasterio.Affine") -> list[BaseGeometry]:
    """The outline of each instance as a polygon in the CRS of `transform`, without further simplification."""
    return [
        shapely.geometry.shape(g)
        for g, v in shapes(instances.astype(np.int32), mask=instances > 0, transform=transform)
        if v > 0
    ]
