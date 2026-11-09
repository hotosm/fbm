"""The file formats of LundAISociety/hot-building-predictions and how they are written.

`channels.parquet` has one row per tile (`project_id`, `tile_id`, `split`) and one fixed-size-binary column per channel. A channel is SIZE x SIZE values of LEVELS levels,
BITS bits each, row by row, most significant bit first, so a cell is CELL bytes; the schema metadata says `size` and `levels`, which is what hot-map's map-inspector `unpack` reads.

`polygons.parquet` has the same tiles in the same order plus `tile_x`, `tile_y` and `instances`, the buildings found on the tile as WKB polygons in lon/lat.

Both are written in parts of PART rows as the run goes, so an interrupted run resumes, and merged into the final file with row groups of ROW_GROUP rows and a page index, the
layout hot-map's map-inspector range requests need (see hot-map/map-inspector/tools/repack_predictions.py).
"""

from __future__ import (
    annotations,  # pyarrow's classes are generic only for the checker (typings/)
)

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

SIZE = 256  # px per side of a stored channel
LEVELS = 16
BITS = 4  # ceil(log2(LEVELS))
CELL = SIZE * SIZE * BITS // 8
CHANNELS = (
    "mask",
    "boundary",
    "contact",
    "vector_x",
    "vector_y",
    "distance",
)  # every channel a model can store; a vector is stored as (v + 1) / 2
METRICS_REPO = (
    "LundAISociety/hot-metrics"  # the scores of every model on every benchmark: schema.json, benchmarks/<dataset version>/, models/<name>/
)
BASELINE = "v1.0-a"  # the model every model's results are compared with: each metric is also given as the model's minus the baseline's
SCHEMA_FILE = (
    Path(__file__).parent / "schema.json"
)  # the metric registry of the metrics repo: THIS copy is the one, the metrics repo's is made from it and has to be the same
PART = 2000  # rows per part file, a multiple of ROW_GROUP
ROW_GROUP = 1000
PAGE_BYTES = 256 * 1024
_SHIFTS = np.arange(BITS - 1, -1, -1, dtype=np.uint8)
_WEIGHTS = (1 << _SHIFTS).astype(np.uint16)

INSTANCE = pa.struct([("instance_id", pa.int32()), ("geometry", pa.binary()), ("score", pa.float32()), ("is_clipped", pa.bool_())])
POLYGON_SCHEMA = pa.schema(
    [
        ("project_id", pa.int32()),
        ("tile_id", pa.string()),
        ("split", pa.string()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("instances", pa.list_(INSTANCE)),
    ]
)
_DICTIONARY_COLUMNS = ("project_id", "tile_id", "split")  # the packed cells do not repeat, so a dictionary would only cost


def to_levels(p: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Probabilities in [0, 1] to levels 0..LEVELS-1 (uint8)."""
    return np.clip(np.rint(p * (LEVELS - 1)), 0, LEVELS - 1).astype(np.uint8)


def pack(levels: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """(N, SIZE*SIZE) levels to (N, CELL) bytes: value i in bits BITS*i.., most significant bit first."""
    bits = ((levels[..., None] >> _SHIFTS) & 1).reshape(len(levels), -1)
    return np.packbits(bits, axis=1)


def unpack(cell: bytes) -> NDArray[np.uint8]:
    """The levels (SIZE*SIZE) of one cell; the inverse of `pack`, and of hot-map's map-inspector `unpack`."""
    bits = np.unpackbits(np.frombuffer(cell, np.uint8))[: SIZE * SIZE * BITS].reshape(-1, BITS)
    return (bits @ _WEIGHTS).astype(np.uint8)


def channel_table(keys: Mapping[str, pa.Array[Any] | pa.ChunkedArray[Any]], levels: Mapping[str, NDArray[np.uint8]]) -> pa.Table:
    """Rows for `channels.parquet`: the key columns and one packed column per channel; `levels[c]` is (N, SIZE*SIZE)."""
    cols = dict(keys)
    for name, v in levels.items():
        packed = np.ascontiguousarray(pack(v))
        cols[name] = pa.FixedSizeBinaryArray.from_buffers(pa.binary(CELL), len(v), [None, pa.py_buffer(packed.tobytes())])
    return pa.table(cols)


def polygon_table(
    keys: Mapping[str, pa.Array[Any] | pa.ChunkedArray[Any]],
    tile_xy: NDArray[np.integer],
    instances: Iterable[Iterable[tuple[int, bytes, float, bool]]],
) -> pa.Table:
    """Rows for `polygons.parquet`: `instances[i]` are the (id, wkb, score, is_clipped) of tile i; `tile_xy` is (N, 2)."""
    cols = {**keys, "tile_x": pa.array(tile_xy[:, 0].astype(np.int32)), "tile_y": pa.array(tile_xy[:, 1].astype(np.int32))}
    cols["instances"] = pa.array([[dict(zip(INSTANCE.names, row)) for row in tile] for tile in instances], pa.list_(INSTANCE))
    return pa.table(cols, schema=POLYGON_SCHEMA)


class WriteOptions(TypedDict):
    compression: str
    write_page_index: bool
    data_page_size: int
    write_batch_size: int
    use_dictionary: list[str]


def write_options(columns: Iterable[str]) -> WriteOptions:
    return WriteOptions(
        compression="snappy",
        write_page_index=True,
        data_page_size=PAGE_BYTES,
        write_batch_size=16,
        use_dictionary=[c for c in _DICTIONARY_COLUMNS if c in columns],
    )


class Parts:
    """Resumable part files of one prediction set: `<work>/<kind>/part-NNNN.parquet`, written atomically, merged into the final files at the end."""

    def __init__(self, work: Path, kinds: tuple[str, ...] = ("channels", "polygons")):
        self.work, self.kinds = work, kinds

    def path(self, kind: str, start: int) -> Path:
        return self.work / kind / f"part-{start // PART:04d}.parquet"

    def done(self, start: int) -> bool:
        return all(self.path(k, start).exists() for k in self.kinds)

    def write(self, kind: str, start: int, table: pa.Table) -> None:
        path = self.path(kind, start)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, f"{path}.tmp", row_group_size=ROW_GROUP, **write_options(table.column_names))
        os.replace(f"{path}.tmp", path)

    def merge(self, kind: str, starts: Iterable[int], final: Path, metadata: Mapping[str, object]) -> None:
        """The parts in order into `final`, with `metadata` in the schema."""
        starts = list(starts)
        schema = pq.read_schema(self.path(kind, starts[0])).with_metadata({k: str(v) for k, v in metadata.items()})
        final.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(f"{final}.tmp", schema, **write_options(schema.names)) as w:
            for s in starts:
                w.write_table(pq.read_table(self.path(kind, s)).cast(schema), row_group_size=ROW_GROUP)
        os.replace(f"{final}.tmp", final)


def check_schema(other: Path) -> None:
    """Stop when the schema.json at `other` (a clone of the metrics repo, a download of it) is not the one the scorer has: the metrics and their formulas must be the same where the
    scores are made and where they are kept. Change `schema.json` here, deliberately, and bring the metrics repo's along."""
    if json.loads(other.read_text()) != json.loads(SCHEMA_FILE.read_text()):
        raise SystemExit(f"{other} differs from {SCHEMA_FILE}: the scores would be made with one and kept with the other")
