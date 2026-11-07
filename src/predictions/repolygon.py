"""Polygons made again from the stored channels of a prediction set, without the model: the same polygons as the run made.

A run makes the polygons of a tile from its stored channels (as 5 bit levels) with MARGIN px of its neighbours' around them (`run._polygons`), and nothing else, so the channels file is enough
to make them again, with other settings or another version of the code. The neighbours are the tiles of the same project in the file; where there is none the margin is zero, as in the run.
"""

import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from predictions.format import SIZE, polygon_table, unpack
from predictions.model import PredictionModel
from predictions.run import _polygons, worker_pool  # pyright: ignore[reportPrivateUsage]  # the run's own step, so that the two cannot differ
from predictions.strided import MARGIN

TILE = re.compile(r"OAM-(\d+)-(\d+)-\d+")
KEYS = ("project_id", "tile_id", "split")


def tile_xy(name: str) -> tuple[int, int]:
    found = TILE.fullmatch(name)
    if found is None:
        raise SystemExit(f"{name} is not the name of a tile (OAM-<x>-<y>-<zoom>)")
    return int(found.group(1)), int(found.group(2))


def polygons_again(model: PredictionModel, channels_file: Path, workers: int = 8) -> pa.Table:
    """The table for `polygons.parquet` from `channels_file`, in its order, for `model` with the settings it has now."""
    with worker_pool(model, workers) as pool:  # before the file is read: reading parquet starts threads
        table = pq.read_table(channels_file)
        missing = [c for c in model.channels if c not in table.column_names]
        if missing:
            raise SystemExit(f"{channels_file} has no channel {missing}: it was made by another kind of model")
        xy = np.array([tile_xy(t) for t in table["tile_id"].to_pylist()], np.int64)
        projects = table["project_id"].to_pylist()
        levels = {
            c: np.stack([unpack(cell).reshape(SIZE, SIZE) for cell in table[c].to_pylist()]) for c in model.channels
        }  # (tiles, SIZE, SIZE) each
        row = {(p, int(x), int(y)): i for i, (p, (x, y)) in enumerate(zip(projects, xy, strict=True))}
        side = SIZE + 2 * MARGIN
        tasks: list[tuple[NDArray[np.uint8], int, int]] = []
        for i, (x, y) in enumerate(xy.tolist()):
            padded = np.zeros((len(model.channels), side, side), np.uint8)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = row.get((projects[i], x + dx, y + dy))
                    if j is None:
                        continue
                    # the part of the neighbour (dx, dy) that lies inside the padded square: where it is in the neighbour, and where it goes
                    src_x = slice(SIZE - MARGIN, SIZE) if dx < 0 else slice(0, MARGIN) if dx > 0 else slice(0, SIZE)
                    src_y = slice(SIZE - MARGIN, SIZE) if dy < 0 else slice(0, MARGIN) if dy > 0 else slice(0, SIZE)
                    dst_x = slice(0, MARGIN) if dx < 0 else slice(MARGIN + SIZE, side) if dx > 0 else slice(MARGIN, MARGIN + SIZE)
                    dst_y = slice(0, MARGIN) if dy < 0 else slice(MARGIN + SIZE, side) if dy > 0 else slice(MARGIN, MARGIN + SIZE)
                    for k, c in enumerate(model.channels):
                        padded[k, dst_y, dst_x] = levels[c][j, src_y, src_x]
            tasks.append((padded, x, y))
        found = pool.map(_polygons, tasks, chunksize=4)
    return polygon_table({name: table[name] for name in KEYS if name in table.column_names}, xy, [v.instances for v in found])
