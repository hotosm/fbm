"""Load tiles (image + label GeoJSON) from a dataset version in the layout described in `pipeline.layout`."""

from collections.abc import Iterator
from functools import cache

import numpy as np
import shapely
from rasterio.features import rasterize

from pipeline.base import GeoJSON, TileMeta
from pipeline.layout import Dataset, geojson_from_buildings, open_dataset


@cache
def dataset(source: str | None = None) -> Dataset:
    """The dataset version at `source` (a folder, `hub:<repo>@<revision>`, or None for the pinned one), opened once."""
    return open_dataset(source)


def split_size(split: str, source: str | None = None) -> int:
    return len(dataset(source).split_rows(split))


def iter_tiles(
    split: str, limit: int | None = None, indices: list[int] | None = None, source: str | None = None
) -> Iterator[tuple[np.ndarray, GeoJSON, TileMeta]]:
    """Yield tiles of `split`: the first `limit`, or the ones at `indices` (positions within the split) in that order."""
    ds = dataset(source)
    rows = ds.split_rows(split)
    if indices is None:
        indices = list(range(len(rows) if limit is None else min(limit, len(rows))))
    for tile in ds.tiles([int(rows[i]) for i in indices]):
        yield tile.image, geojson_from_buildings(tile.buildings), tile.meta


def label_mask(geojson: GeoJSON, meta: TileMeta) -> np.ndarray:
    """The labels rasterised on the tile grid, True inside a building. The dataset stores no masks: this is the mask."""
    geoms = [shapely.geometry.shape(f["geometry"]) for f in geojson["features"] if f.get("geometry")]
    if not geoms:
        return np.zeros((meta.height, meta.width), dtype=bool)
    return rasterize(geoms, out_shape=(meta.height, meta.width), transform=meta.transform).astype(bool)
