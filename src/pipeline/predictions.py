"""The buildings a model found on the tiles of a dataset version, read from a prediction set in LundAISociety/hot-building-predictions.

The pipeline runs no model: steps that compare the labels with what a model sees read it from a prediction set that was made once
(`make-predictions`). A set is looked up by tile key, so it works for any version whose tiles the set covers, and a tile it does not
cover is an error rather than a silent gap. Only `polygons.parquet` is read (tens of MB, the 32-level channels are GBs): the
buildings as polygons in lon/lat, rasterised on the tile's own grid.

`PREDICTION_SET` is the set the pipeline uses by default, the U-Net EfficientNet's; `REVISION` pins the repo to a commit.
"""

from functools import cached_property

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from huggingface_hub import (
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
)
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from pipeline.base import TileMeta
from pipeline.dataset import rasterise

REPO = "LundAISociety/hot-building-predictions"
REVISION = "77262eed4c2ac41d71e104ffda3ffc92519b2fc6"
PREDICTION_SET = "unet-efficientnet"


class PredictionSet:
    """One prediction set. Opening is free; the polygons are downloaded (once, to the hub cache) and indexed on first use."""

    def __init__(self, prediction_id: str = PREDICTION_SET, repo: str = REPO, revision: str = REVISION):
        self.id, self.repo, self.revision = prediction_id, repo, revision

    @cached_property
    def tiles(self) -> "tuple[dict[tuple[int, int, int], int], NDArray[np.int32], pa.Array[bytes], NDArray[np.bool_], NDArray[np.float32]]":
        """Row of each tile key, and the buildings of all tiles as one flat WKB array (and whether the tile border cut
        each, and its score) with the offsets that cut it per tile. The WKB stays in arrow's buffers, a fraction of the memory of a
        Python object per building, and is read per tile."""
        path = hf_hub_download(self.repo, f"predictions/{self.id}/polygons.parquet", repo_type="dataset", revision=self.revision)
        table = pq.read_table(path, columns=["project_id", "tile_x", "tile_y", "instances"])
        keys = zip(*(table[c].to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True)
        instances = table.column("instances").combine_chunks()
        wkb = pc.struct_field(instances.values, "geometry")
        clipped = pc.struct_field(instances.values, "is_clipped").to_numpy(zero_copy_only=False)
        score = pc.struct_field(instances.values, "score").to_numpy(zero_copy_only=False)
        return {key: row for row, key in enumerate(keys)}, instances.offsets.to_numpy(), wkb, clipped, score

    def __getstate__(self) -> dict[str, object]:
        """Without the loaded polygons, so a set sent to a worker process is small; the worker loads them itself."""
        return {k: v for k, v in self.__dict__.items() if k != "tiles"}

    def __contains__(self, key: tuple[int, int, int]) -> bool:
        return key in self.tiles[0]

    def buildings(self, key: tuple[int, int, int]) -> list[BaseGeometry]:
        """The buildings the model found on tile `key` (project_id, tile_x, tile_y), in lon/lat."""
        return self.pieces(key)[0]

    def pieces(self, key: tuple[int, int, int]) -> tuple[list[BaseGeometry], list[bool]]:
        """The buildings on tile `key` as `buildings` gives them, and for each whether the tile border cut it."""
        start, end = self._span(key)
        _, _, wkb, clipped, _ = self.tiles
        return list(shapely.from_wkb(wkb[start:end].to_numpy(zero_copy_only=False))), [bool(c) for c in clipped[start:end]]

    def scored(self, key: tuple[int, int, int]) -> tuple[list[BaseGeometry], list[float]]:
        """The buildings on tile `key` as `buildings` gives them, and the model's score of each (its mean probability)."""
        start, end = self._span(key)
        _, _, wkb, _, score = self.tiles
        return list(shapely.from_wkb(wkb[start:end].to_numpy(zero_copy_only=False))), [float(s) for s in score[start:end]]

    def _span(self, key: tuple[int, int, int]) -> tuple[int, int]:
        rows, offsets, *_ = self.tiles
        if key not in rows:
            raise KeyError(f"prediction set {self.id!r} has no tile {key}: make predictions for this dataset version first")
        return int(offsets[rows[key]]), int(offsets[rows[key] + 1])

    def mask(self, meta: TileMeta) -> NDArray[np.bool_]:
        """True where the model sees a building, on the pixel grid of the tile."""
        return rasterise(self.buildings(meta.key), (meta.height, meta.width), meta.transform)
