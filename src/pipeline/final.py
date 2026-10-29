"""Run the final steps over the tile files of a run, after the labels are moved.

A final step is a tile step (`pipeline.base.Step`) that must see the labels where they end up, such as `nodata`, which
cuts labels out of the no-data padding: run before the labels are moved, a shift could put a label back onto it. Final
steps change labels but never drop a tile. A file whose labels no step changed is left as it is. `final.csv` has a row
per tile: key, <step>_confidence..., <step>_info... as in results.csv. The `ignore` areas the steps give (see
`pipeline.steps.missing`) are cut to the tile and written to `ignore.parquet`, a row per tile that has any, sorted by key;
the tile files do not change for them, so the dataset's schema stays the same.
"""

import csv
import io
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from PIL import Image
from shapely.geometry.base import BaseGeometry

from pipeline.base import Step, TileMeta
from pipeline.layout import (
    BUILDING,
    KEY,
    SCHEMA,
    Piece,
    Tile,
    TileRow,
    clip_to_tile,
    from_pieces,
    to_pieces,
    write_part,
)

IGNORE_SCHEMA = pa.schema([("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("ignore", pa.list_(pa.binary()))])


class IgnoreRow(TypedDict):
    project_id: int
    tile_x: int
    tile_y: int
    ignore: list[bytes]  # WKB


def _tile(row: TileRow, split: str) -> Tile:
    with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
        image = np.asarray(im.convert("RGB"))
    meta = TileMeta(row["project_id"], row["tile_x"], row["tile_y"], image.shape[1], image.shape[0])
    return Tile(image, from_pieces(row["labels"]), meta, split, row["image"]["bytes"])


def run_final(out_dir: Path, steps: Sequence[Step]) -> int:
    """Run `steps` over every tile in `out_dir/tiles`, rewriting the files whose labels changed. Returns how many tiles
    changed."""
    if not steps:
        return 0
    names = [step.__module__.rsplit(".", 1)[-1] for step in steps]
    rows_out: list[list[str | int | float]] = [["project_id", "tile_x", "tile_y", *(f"{n}_confidence" for n in names), *(f"{n}_info" for n in names)]]
    changed = 0
    ignored: list[IgnoreRow] = []
    for path in sorted((out_dir / "tiles").glob("*.parquet")):
        table = pq.read_table(path)
        labels: list[list[Piece]] = []
        file_changed = False
        for row in table.select([*KEY, "image", "labels"]).to_pylist():
            tile = _tile(row, path.stem.split("-")[0])
            buildings = tile.buildings
            confidences: list[float] = []
            infos: list[str] = []
            ignore: list[BaseGeometry] = []
            for step in steps:
                result = step(tile.image, buildings, tile.meta)
                buildings = result.buildings
                confidences.append(result.confidence)
                infos.append(json.dumps(result.info))
                ignore += [g for g in (clip_to_tile(a, tile.meta.tile_x, tile.meta.tile_y) for a in result.ignore) if g is not None]
            if ignore:
                project_id, tile_x, tile_y = tile.meta.key
                ignored.append(
                    {"project_id": project_id, "tile_x": tile_x, "tile_y": tile_y, "ignore": [shapely.to_wkb(g) for g in ignore]}
                )
            pieces = to_pieces(buildings, tile.meta.tile_x, tile.meta.tile_y) if buildings is not tile.buildings else row["labels"]
            if pieces != row["labels"]:
                file_changed = True
                changed += 1
            labels.append(pieces)
            rows_out.append([*tile.meta.key, *confidences, *infos])
        if file_changed:
            table = table.set_column(table.schema.get_field_index("labels"), "labels", pa.array(labels, type=pa.list_(BUILDING)))
            write_part(table.replace_schema_metadata(SCHEMA.metadata), path.with_suffix(".tmp"))
            os.replace(path.with_suffix(".tmp"), path)
    with (out_dir / "final.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows_out)
    if ignored:
        table = pa.Table.from_pylist(ignored, schema=IGNORE_SCHEMA).sort_by([(k, "ascending") for k in KEY])
        pq.write_table(table, out_dir / "ignore.tmp")
        os.replace(out_dir / "ignore.tmp", out_dir / "ignore.parquet")
    else:
        (out_dir / "ignore.parquet").unlink(missing_ok=True)
    return changed
