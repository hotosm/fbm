"""Load tiles (image + label GeoJSON) from the pinned HOT dataset."""

import json
from collections.abc import Iterator

import numpy as np
from datasets import load_dataset

from inference.model import DATASET_REPO, DATASET_REVISION
from pipeline.base import GeoJSON, TileMeta


def split_size(split: str) -> int:
    return len(load_dataset(DATASET_REPO, split=split, revision=DATASET_REVISION))


def iter_tiles(
    split: str, limit: int | None = None, indices: list[int] | None = None
) -> Iterator[tuple[np.ndarray, GeoJSON, TileMeta]]:
    """Yield tiles of `split`: the first `limit`, or the ones at `indices` (dataset row numbers) in that order."""
    ds = load_dataset(DATASET_REPO, split=split, revision=DATASET_REVISION)
    if indices is None:
        indices = list(range(len(ds) if limit is None else min(limit, len(ds))))
    ds = ds.select(indices).remove_columns("mask")
    for index, row in zip(indices, ds, strict=True):
        image = np.asarray(row["image"].convert("RGB"))
        meta = TileMeta(
            index=index,
            tile_id=row["tile_id"],
            project_id=row["project_id"],
            west=row["bbox_west"],
            south=row["bbox_south"],
            east=row["bbox_east"],
            north=row["bbox_north"],
            width=image.shape[1],
            height=image.shape[0],
        )
        yield image, json.loads(row["label_geojson"]), meta
