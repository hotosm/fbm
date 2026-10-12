"""Run the cell steps over the z19 cells that several kept tiles share.

Tiles overlap only when they are the same z19 cell, from different projects. A cell step gets every copy of one such cell,
from any file or split, with its labels after the steps, and returns the copies to keep; the next cell step gets those,
until one is left. The others are removed from the tile files and marked dropped in `results/<file>.csv`. `cells.csv`
has a row per copy: key, split, dropped_by and the steps' info as JSON.
"""

import csv
import io
import json
import os
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from pipeline.base import CellResult, Key, TileMeta
from pipeline.layout import KEY, Tile, from_pieces, write_part

CellStep = Callable[[list[Tile]], CellResult]


def _tile(row: dict, split: str) -> Tile:
    with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
        image = np.asarray(im.convert("RGB"))
    meta = TileMeta(row["project_id"], row["tile_x"], row["tile_y"], image.shape[1], image.shape[0])
    return Tile(image, from_pieces(row["labels"]), meta, split, row["image"]["bytes"])


def run_cells(out_dir: Path, steps: list[CellStep]) -> int:
    """Run `steps` over the shared cells of the tile files in `out_dir`. Returns how many tiles were dropped."""
    parts = sorted((out_dir / "tiles").glob("*.parquet"))
    keys = {p: list(zip(*(pq.read_table(p, columns=list(KEY)).column(k).to_pylist() for k in KEY), strict=True)) for p in parts}
    by_cell: dict[tuple[int, int], list[Key]] = defaultdict(list)
    for k in (k for ks in keys.values() for k in ks):
        by_cell[k[1:]].append(k)
    shared = {k for copies in by_cell.values() if len(copies) > 1 for k in copies}
    if not steps or not shared:
        return 0

    cells: dict[tuple[int, int], list[Tile]] = defaultdict(list)
    for p in parts:
        if not shared.isdisjoint(keys[p]):
            rows = pq.read_table(p, columns=[*KEY, "image", "labels"]).filter(pa.array([k in shared for k in keys[p]]))
            for row in rows.to_pylist():
                cells[(row["tile_x"], row["tile_y"])].append(_tile(row, p.stem.split("-")[0]))

    dropped_by: dict[Key, str] = {}
    info: dict[Key, dict[str, dict]] = defaultdict(dict)
    for tiles in cells.values():
        for step in steps:
            if len(tiles) < 2:
                break
            name, result = step.__module__.rsplit(".", 1)[-1], step(tiles)
            for t in tiles:
                info[t.meta.key][name] = result.info.get(t.meta.key, {})
                if t.meta.key not in result.keep:
                    dropped_by[t.meta.key] = name
            tiles = [t for t in tiles if t.meta.key in result.keep]

    for p in parts:
        if dropped_by.keys().isdisjoint(keys[p]):
            continue
        table = pq.read_table(p).filter(pa.array([k not in dropped_by for k in keys[p]]))
        if len(table):
            write_part(table, p.with_suffix(".tmp"))
            os.replace(p.with_suffix(".tmp"), p)
        else:  # the manifest has no place for an empty file
            p.unlink()
        results = out_dir / "results" / f"{p.stem}.csv"
        with results.open(newline="") as f:
            header, *rows = list(csv.reader(f))
        for row in rows:
            if (key := (int(row[0]), int(row[1]), int(row[2]))) in dropped_by:
                row[3], row[4] = "True", dropped_by[key]
        with results.open("w", newline="") as f:
            csv.writer(f).writerows([header, *rows])

    with (out_dir / "cells.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["project_id", "tile_x", "tile_y", "split", "dropped_by", "info"])
        for cell in sorted(cells):
            for t in sorted(cells[cell], key=lambda t: t.meta.key):
                w.writerow([*t.meta.key, t.split, dropped_by.get(t.meta.key, ""), json.dumps(info[t.meta.key])])
    return len(dropped_by)
