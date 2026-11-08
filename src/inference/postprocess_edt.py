"""Model maps -> building instances for the decoders that predict a mask and a normalised distance transform (the U-Net of nilsho01/unet-effb4-dist3-buildings).

The foreground is the mask above the threshold the model was selected at. Its seeds are the connected regions of the pixels whose distance is above `seed_edt`, and the buildings are the
watershed of the distance transform of the foreground from those seeds, within the foreground (foreground regions without a seed stay background, as in the model card). Needs scipy and scikit-image.
"""

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from typing import Self

import numpy as np
from numpy.typing import NDArray

type Maps = NDArray[np.float32]
type Labels = NDArray[np.int32]


@dataclass(frozen=True)
class Settings:
    mask_thresh: float = 0.5  # mask probability above which a pixel is building (the model's own is in its best_threshold.json)
    seed_edt: float = 0.5  # distance above which a pixel seeds a building

    @classmethod
    def from_pairs(cls, pairs: Iterable[str], base: Self | None = None) -> Self:
        """`base` (the defaults) with the settings given as `NAME=VALUE` (any case), each cast to the type of the setting."""
        base, known = base or cls(), {f.name for f in fields(cls)}
        given = {k.strip().lower(): v for k, v in (pair.split("=") for pair in pairs)}
        if unknown := given.keys() - known:
            raise ValueError(f"unknown settings {sorted(unknown)}; known: {sorted(known)}")
        return replace(base, **{k: type(getattr(base, k))(v) for k, v in given.items()})


DEFAULT = Settings()
TUNABLE = ("mask_thresh", "seed_edt")  # what a sweep moves


def _flood(foreground: NDArray[np.bool_], seeds: Labels) -> Labels:
    """Watershed of the distance transform of `foreground` from `seeds`, within it."""
    import scipy.ndimage as ndi
    from skimage.segmentation import watershed  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional, imported when instances are made

    distance: NDArray[np.float64] = ndi.distance_transform_edt(foreground)
    return watershed(-distance, markers=seeds, mask=foreground).astype(np.int32)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped package


def instance_map(mask: Maps, edt: Maps, settings: Settings = DEFAULT) -> Labels:
    """Instance ids (1..N, 0 = background) of a tile's mask probability and normalised distance, [H, W] int32."""
    import scipy.ndimage as ndi

    foreground = mask > settings.mask_thresh
    if not foreground.any():
        return np.zeros(foreground.shape, np.int32)
    seeds: Labels = ndi.label((edt > settings.seed_edt) & foreground)[0]
    return _flood(foreground, seeds)
