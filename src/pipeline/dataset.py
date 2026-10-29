"""Load tiles (image, buildings, meta) from a dataset version in the layout described in `pipeline.layout`."""

from collections.abc import Iterable
from functools import cache

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.features import rasterize
from shapely.geometry.base import BaseGeometry

from pipeline.layout import Dataset, open_dataset


@cache
def dataset(source: str | None = None) -> Dataset:
    """The dataset version at `source` (a folder, `hub:<repo>@<revision>`, or None for the pinned one), opened once."""
    return open_dataset(source)


def rasterise(geoms: Iterable[BaseGeometry | None], shape: tuple[int, int], transform: "rasterio.Affine") -> NDArray[np.bool_]:
    """The geometries (in the CRS of `transform`) burnt into a grid of `shape`, True inside one."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return np.asarray(rasterize(geoms, out_shape=shape, transform=transform), dtype=bool)

