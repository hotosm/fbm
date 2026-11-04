"""Model maps -> building instances for the decoders that predict contact dams or a depth map instead of a vector.

Two kinds, both from `postprocess_v02.py` in LundAISociety/dinov3-building-segmenter-by-dataset (which the v0.2 to v0.4 models were published with):

- contact (the v0.0 and v0.1 models, v0.2-contact, the asymmetric-loss model): the third map is the dams between touching
  buildings. Seeds are the interior probability above `interior_thresh`, cut apart where the dams are, and flooded over the inverted
  interior plus the perimeter and the (strongly weighted) dams, within the building domain, so seeds meet along the dams.
- depth (v0.2-depth): the third map is each building's distance to its outline, normalised to 1 at its centre. Seeds are the depth
  above `depth_seed`, flooded down the depth, so two touching buildings split where the depth between their centres is lowest.

Self-contained (numpy and opencv). The vector kind is `postprocess_vector`.
"""

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

type Maps = NDArray[np.float32]
type Labels = NDArray[np.int32]

_K3 = np.ones((3, 3), np.uint8)
_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


@dataclass(frozen=True)
class Settings:
    interior_thresh: float = 0.55  # interior probability that seeds a building (contact)
    contact_thresh: float = 0.35  # contact probability that cuts the seeds apart (contact)
    footprint_interior: float = 0.28  # interior probability that already counts as building
    footprint_border: float = 0.30  # perimeter probability that counts as building when it touches a seed
    footprint_contact: float = 0.20  # a contact dam is building territory, never background (contact)
    seam_weight: float = 2.5  # how much more the contact map weighs than the perimeter when flooding (contact)
    depth_seed: float = 0.5  # depth above which a pixel seeds its building (depth)
    footprint_depth: float = 0.1  # depth that counts as building (depth)
    ring_depth: float = (
        0.05  # below this the flood surface is 0, so a building's outer ring floods from it, not from the background (depth)
    )
    min_instance_area: int = 25  # px, smaller instances are dropped

    @classmethod
    def from_pairs(cls, pairs: Iterable[str], base: Self | None = None) -> Self:
        """`base` (the defaults) with the settings given as `NAME=VALUE` (any case), each cast to the type of the setting."""
        base, known = base or cls(), {f.name for f in fields(cls)}
        given = {k.strip().lower(): v for k, v in (pair.split("=") for pair in pairs)}
        if unknown := given.keys() - known:
            raise ValueError(f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
        return replace(base, **{k: type(getattr(base, k))(v) for k, v in given.items()})


DEFAULT = Settings()


def contact_instances(interior: Maps, boundary: Maps, contact: Maps, settings: Settings = DEFAULT) -> Labels:
    """Instance ids (1..N, 0 = background) of a tile's interior, perimeter and contact-dam maps, [H, W] int32."""
    seeds = (interior > settings.interior_thresh).astype(np.uint8)
    dams = (
        cv2.dilate((contact > settings.contact_thresh).astype(np.uint8), _K3) > 0
    )  # dilated by a pixel, so seeds are cleanly disconnected
    seeds[dams] = 0
    seeds = np.asarray(cv2.morphologyEx(seeds, cv2.MORPH_OPEN, _K3), np.uint8)
    footprint = ((interior > settings.footprint_interior) | (contact > settings.footprint_contact)).astype(np.uint8)
    walls = np.clip(boundary + settings.seam_weight * contact, 0.0, 1.0)
    surface = np.clip((1.0 - interior) + walls, 0.0, 1.0).astype(np.float32)
    return _flood(seeds, footprint, boundary, surface, settings)


def depth_instances(interior: Maps, boundary: Maps, depth: Maps, settings: Settings = DEFAULT) -> Labels:
    """Instance ids of a tile's interior, perimeter and depth maps, [H, W] int32."""
    deep = (depth > settings.depth_seed).astype(np.uint8)  # the deep middle of each building
    seeds = np.asarray(cv2.morphologyEx(deep, cv2.MORPH_OPEN, _K3), np.uint8)
    footprint = ((interior > settings.footprint_interior) | (depth > settings.footprint_depth)).astype(np.uint8)
    # flooded down the depth. A large building's seed lies far from its outline, so the perimeter joins where it touches the domain, not the seed.
    # The inverted depth peaks on the outer ring, where the background meets the building and would take it: there the surface is 0 instead
    surface = np.where(depth > settings.ring_depth, np.clip(1.0 - depth, 0.0, 1.0), 0.0).astype(np.float32)
    return _flood(seeds, footprint, boundary, surface, settings, attach_to=footprint)


def _flood(
    seeds: NDArray[np.uint8],
    footprint: NDArray[np.uint8],
    boundary: Maps,
    surface: Maps,
    settings: Settings,
    attach_to: NDArray[np.uint8] | None = None,
) -> Labels:
    """The marker-controlled watershed from `seeds` over `surface` within `footprint`, plus the perimeter within two pixels of `attach_to` (the seeds unless given)."""
    n, found = cv2.connectedComponents(seeds)
    if n <= 1:
        return np.zeros(seeds.shape, np.int32)
    markers: NDArray[np.int32] = np.asarray(found, np.int32) + 1  # 0 = unknown, 1 = background, 2.. = instances
    near_seed = cv2.dilate(seeds if attach_to is None else attach_to, _K3, iterations=2) > 0
    footprint = footprint | ((boundary > settings.footprint_border) & near_seed).astype(np.uint8)
    footprint = np.maximum(footprint, seeds)
    markers[footprint == 0] = 1
    markers[(footprint == 1) & (seeds == 0)] = 0
    cv2.watershed(cv2.cvtColor((surface * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), markers)
    # instances of at least min_instance_area px, numbered from 1
    out = np.zeros(markers.shape, np.int32)
    next_id = 1
    for m in range(2, n + 1):
        pixels = markers == m
        if pixels.sum() >= settings.min_instance_area:
            out[pixels] = next_id
            next_id += 1
    # the seam (-1) between instances, inside the domain, goes to the nearest instance
    seam = (markers == -1) & (footprint > 0)
    if seam.any() and out.any():
        grown = cv2.dilate(out.astype(np.float32), _CROSS).astype(np.int32)
        out[seam] = grown[seam]
    return out
