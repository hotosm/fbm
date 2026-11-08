"""Model maps -> building instances for the decoders that predict a mask and a signed distance (dinov3-hot v5).

The foreground is the mask above a threshold. Its seeds are the local maxima of the distance in the small blobs, and the h-maxima of the distance (the peaks that stand out by `h_maxima_depth`) in
the large ones, so a single large roof yields one instance and not one per bump. The buildings are the watershed of the inverted distance from the seeds, within the foreground.
(`dinov3_hot.infer.instance_separate`.) Needs scipy and scikit-image.
"""

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

type Maps = NDArray[np.float32]
type Mask = NDArray[np.bool_]
type Labels = NDArray[np.int32]


@dataclass(frozen=True)
class Settings:
    mask_thresh: float = 0.5  # mask probability above which a pixel is building
    seed_min_distance: int = 4  # px between the seeds of the small blobs
    large_blob_px: int = 1500  # blobs above this seed on h-maxima, the others on local maxima
    h_maxima_depth: float = 0.2  # how far a peak of the distance (in [-1, 1]) has to stand out to seed a large blob

    @classmethod
    def from_pairs(cls, pairs: Iterable[str], base: Self | None = None) -> Self:
        """`base` (the defaults) with the settings given as `NAME=VALUE` (any case), each cast to the type of the setting."""
        base, known = base or cls(), {f.name for f in fields(cls)}
        given = {k.strip().lower(): v for k, v in (pair.split("=") for pair in pairs)}
        if unknown := given.keys() - known:
            raise ValueError(f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
        return replace(base, **{k: type(getattr(base, k))(v) for k, v in given.items()})


DEFAULT = Settings()
TUNABLE = ("mask_thresh", "seed_min_distance", "h_maxima_depth", "large_blob_px")  # what a sweep moves


def _peaks(distance: Maps, region: Mask, min_distance: int) -> Mask:
    """The local maxima of `distance` at least `min_distance` px apart within `region`, as a mask."""
    from skimage.feature import peak_local_max  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional, imported when instances are made

    labels = region.astype(np.uint8)
    found_at: object = peak_local_max(distance, min_distance=min_distance, labels=labels, exclude_border=False)  # pyright: ignore[reportUnknownVariableType]  # untyped package
    coords = np.asarray(found_at, np.intp)  # pyright: ignore[reportUnknownArgumentType]
    found = np.zeros(region.shape, np.bool_)
    if len(coords):
        found[coords[:, 0], coords[:, 1]] = True
    return found


def _h_maxima(distance: Maps, depth: float) -> Mask:
    """The h-maxima of `distance` (the peaks that stand out by `depth`) as a mask."""
    from skimage.morphology import h_maxima  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional, imported when instances are made

    return h_maxima(distance, depth).astype(np.bool_)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped package


def _flood(distance: Maps, markers: Labels, region: Mask) -> Labels:
    """Watershed of `-distance` from `markers`, within `region`."""
    from skimage.segmentation import watershed  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional, imported when instances are made

    return watershed(-distance, markers=markers, mask=region).astype(np.int32)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped package


def instance_map(mask: Maps, distance: Maps, settings: Settings = DEFAULT) -> Labels:
    """Instance ids (1..N, 0 = background) of a tile's mask probability and signed distance in [-1, 1], [H, W] int32."""
    import scipy.ndimage as ndi

    foreground = mask > settings.mask_thresh
    if not foreground.any():
        return np.zeros(foreground.shape, np.int32)
    components: Labels = ndi.label(foreground)[0]
    large = np.bincount(components.ravel()) > settings.large_blob_px
    large[0] = False
    large_mask = large[components]
    seeds = _peaks(distance, foreground & ~large_mask, settings.seed_min_distance)
    if large_mask.any():
        flat = distance.astype(np.float32, copy=True)
        flat[~large_mask] = float(flat[large_mask].min())
        seeds |= _h_maxima(flat, settings.h_maxima_depth) & large_mask
    markers: Labels
    markers, count = ndi.label(seeds)
    return _flood(distance, markers, foreground) if count else components
