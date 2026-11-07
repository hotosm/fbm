"""The tiles of a dataset version in the order of the output files, decoded ahead of the model.

The order is the one the files are sorted in: (project_id, tile_x, tile_y) over all splits. A project's tiles then sit together, which is what lets a viewer read one
tile from the file with a couple of range requests, and what lets a run read each row group of the dataset about once.
"""

from __future__ import (
    annotations,  # pyarrow's classes are generic only for the checker (typings/)
)

import io
import queue
import threading
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from PIL import Image

from pipeline.layout import Dataset
from pipeline.tile import tile_id
from predictions.format import PART, SIZE
from predictions.model import Prediction

KEPT_ROW_GROUPS = 8  # decoded image columns kept: a project can span splits, so its tiles alternate between a few row groups


@dataclass(frozen=True)
class Batch:
    part: int  # the first row of the part this batch belongs to
    rows: NDArray[np.intp]  # positions in the output order
    images: NDArray[np.uint8]  # (B, SIZE, SIZE, 3)
    prediction: Prediction | None = None  # the model's output for these tiles, when the stream has made it (`strided.StridedStream`)


class TileStream:
    """`dataset`'s tiles in output order. `sample` > 0 keeps that many tiles, evenly spread over the order (for a test run)."""

    stride = 0  # px between strided windows; 0 for tiles predicted one by one (see `strided.StridedStream`)

    def __init__(self, dataset: Dataset, sample: int = 0, decoders: int = 6) -> None:
        self.dataset = dataset
        keys = dataset.keys
        self.project: NDArray[np.int64] = keys.column("project_id").to_numpy()
        self.x: NDArray[np.int64] = keys.column("tile_x").to_numpy()
        self.y: NDArray[np.int64] = keys.column("tile_y").to_numpy()
        sizes = [pq.ParquetFile(dataset.file(f["path"])).metadata for f in dataset.files]
        groups = [m.row_group(g).num_rows for m in sizes for g in range(m.num_row_groups)]
        self._where = [(i, g) for i, m in enumerate(sizes) for g in range(m.num_row_groups)]  # (file, row group) of each group
        self._group_start = np.cumsum([0, *groups])
        order = np.lexsort((self.y, self.x, self.project))
        self.total = len(order)
        self.order = order[np.linspace(0, self.total - 1, sample).astype(int)] if sample else order
        self._split: NDArray[np.str_] = np.repeat([f["split"] for f in dataset.files], [f["rows"] for f in dataset.files])
        self._images: OrderedDict[int, list[bytes]] = OrderedDict()
        self._decoders = decoders

    def __len__(self) -> int:
        return len(self.order)

    def parts(self) -> list[tuple[int, int]]:
        """(first, last + 1) positions of each part of PART rows."""
        return [(a, min(a + PART, len(self))) for a in range(0, len(self), PART)]

    def keys(self, rows: NDArray[np.intp]) -> dict[str, pa.Array[Any]]:
        """The key columns of the files for the tiles at output positions `rows`."""
        r = self.order[rows]
        return {
            "project_id": pa.array(self.project[r].astype(np.int32)),
            "tile_id": pa.array([tile_id(int(x), int(y)) for x, y in zip(self.x[r], self.y[r])]),
            "split": pa.array(self._split[r]),
        }

    def tile_xy(self, rows: NDArray[np.intp]) -> NDArray[np.int64]:
        r = self.order[rows]
        return np.column_stack([self.x[r], self.y[r]])

    def _group_images(self, row: int) -> tuple[list[bytes], int]:
        """The encoded images of the row group holding dataset row `row`, and the row's place in it."""
        g = int(np.searchsorted(self._group_start, row, side="right")) - 1
        if g not in self._images:
            f, rg = self._where[g]
            column = pq.ParquetFile(self.dataset.file(self.dataset.files[f]["path"])).read_row_group(rg, columns=["image"])["image"]
            self._images[g] = list(column.combine_chunks().field("bytes").to_pylist())
            while len(self._images) > KEPT_ROW_GROUPS:
                self._images.popitem(last=False)
        return self._images[g], row - int(self._group_start[g])

    @staticmethod
    def decode(encoded: bytes) -> NDArray[np.uint8]:
        with Image.open(io.BytesIO(encoded)) as opened:
            im = opened.convert("RGB")
            return np.asarray(im if im.size == (SIZE, SIZE) else im.resize((SIZE, SIZE), Image.Resampling.BILINEAR), np.uint8)

    def batches(self, parts: list[tuple[int, int]], size: int) -> Iterator[Batch]:
        """Batches of `size` tiles over `parts`, read and decoded in the background while the caller works on the previous one."""
        ready: queue.Queue[Batch | None] = queue.Queue(3)
        pool = ThreadPoolExecutor(self._decoders)

        def produce() -> None:
            for a, b in parts:
                for s in range(a, b, size):
                    rows = np.arange(s, min(s + size, b))
                    encoded: list[bytes] = []
                    for r in self.order[rows]:
                        images, i = self._group_images(int(r))
                        encoded.append(images[i])
                    ready.put(Batch(a, rows, np.stack(list(pool.map(self.decode, encoded)))))
            ready.put(None)

        threading.Thread(target=produce, daemon=True).start()
        while (batch := ready.get()) is not None:
            yield batch
        pool.shutdown()
