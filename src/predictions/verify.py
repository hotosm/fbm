"""Read the finished files back and check them against the dataset: the same tiles in the same order, the cell size, channels that decode, polygons that parse."""

from __future__ import (
    annotations,  # pyarrow's classes are generic only for the checker (typings/)
)

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from predictions.format import CELL, INSTANCE, LEVELS, SIZE, unpack
from predictions.model import PredictionModel
from predictions.tiles import TileStream

SAMPLE = 200  # cells and geometries read back


def verify(folder: Path, stream: TileStream, model: PredictionModel) -> list[str]:
    """The problems found in `folder`'s two files (empty when they are fine)."""
    expected: dict[str, Sequence[object]] = {k: v.to_pylist() for k, v in stream.keys(np.arange(len(stream))).items()}
    return _channels(folder / "channels.parquet", expected, model) + _polygons(folder / "polygons.parquet", expected)


def _cells(column: pa.ChunkedArray[Any]) -> list[bytes]:
    """The first SAMPLE cells of a channel column."""
    cells = column.slice(0, SAMPLE).to_pylist()
    assert all(isinstance(cell, bytes) for cell in cells)
    return [cell for cell in cells if isinstance(cell, bytes)]


def _channels(path: Path, expected: dict[str, Sequence[object]], model: PredictionModel) -> list[str]:
    problems: list[str] = []
    f = pq.ParquetFile(path)
    meta: dict[str, str] = {k.decode(): v.decode() for k, v in (f.schema_arrow.metadata or {}).items()}
    if (meta.get("size"), meta.get("levels")) != (str(SIZE), str(LEVELS)):
        problems.append(f"{path.name}: metadata size/levels are {meta.get('size')}/{meta.get('levels')}")
    table = f.read()
    problems += [f"{path.name}: column {k} differs from the dataset's tiles" for k, v in expected.items() if table[k].to_pylist() != v]
    if set(table.column_names) != {*expected, *model.channels}:
        problems.append(f"{path.name}: columns {table.column_names}, expected the keys and {list(model.channels)}")
        return problems
    for name in model.channels:
        width = getattr(f.schema_arrow.field(name).type, "byte_width", None)
        if width != CELL:
            problems.append(f"{path.name}: {name} cells are {width} bytes, expected {CELL}")
        elif any(unpack(cell).max() >= LEVELS for cell in _cells(table[name])):
            problems.append(f"{path.name}: {name} has a level of {LEVELS} or more")
    return problems


def _polygons(path: Path, expected: dict[str, Sequence[object]]) -> list[str]:
    problems: list[str] = []
    table = pq.read_table(path)
    if table.schema.field("instances").type != pa.list_(INSTANCE):
        problems.append(f"{path.name}: instances is {table.schema.field('instances').type}")
    problems += [f"{path.name}: column {k} differs from the dataset's tiles" for k, v in expected.items() if table[k].to_pylist() != v]
    geometries: list[bytes] = [i["geometry"] for tile in table["instances"].slice(0, SAMPLE * 5).to_pylist() for i in tile][:SAMPLE]
    invalid = [g for g in geometries if not shapely.is_valid(shapely.from_wkb(g))]
    if invalid:
        problems.append(f"{path.name}: {len(invalid)} of the first {len(geometries)} geometries are invalid")
    return problems
