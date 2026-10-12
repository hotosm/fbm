"""Load tiles (image, buildings, meta) from a dataset version in the layout described in `pipeline.layout`."""

from collections.abc import Iterable, Iterator
from functools import cache

import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, TileMeta
from pipeline.layout import Dataset, Tile, open_dataset


@cache
def dataset(source: str | None = None) -> Dataset:
    """The dataset version at `source` (a folder, `hub:<repo>@<revision>`, or None for the pinned one), opened once."""
    return open_dataset(source)


def split_size(split: str, source: str | None = None) -> int:
    return len(dataset(source).split_rows(split))


def iter_tiles(split: str, limit: int | None = None, indices: list[int] | None = None, source: str | None = None) -> Iterator[Tile]:
    """Yield tiles of `split`: the first `limit`, or the ones at `indices` (positions within the split) in that order."""
    ds = dataset(source)
    rows = ds.split_rows(split)
    if indices is None:
        indices = list(range(len(rows) if limit is None else min(limit, len(rows))))
    yield from ds.tiles([int(rows[i]) for i in indices])


def rasterise(geoms: Iterable[BaseGeometry], shape: tuple[int, int], transform: "rasterio.Affine") -> np.ndarray:
    """The geometries (in the CRS of `transform`) burnt into a grid of `shape`, True inside one."""
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return np.asarray(rasterize(geoms, out_shape=shape, transform=transform), dtype=bool)


def label_mask(buildings: Iterable[Building], meta: TileMeta) -> np.ndarray:
    """The buildings rasterised on the tile grid, True inside a building. The dataset stores no masks: this is the mask."""
    return rasterise((b.geometry for b in buildings), (meta.height, meta.width), meta.transform)
