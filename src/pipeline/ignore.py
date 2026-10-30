"""The areas of the tiles whose labels are doubtful, and how much training should trust them: `ignore.parquet`.

    project_id, tile_x, tile_y   the key of the tile (int32), one row per tile that has an area, sorted by key
    areas                        list<struct<geometry, kind, p, weights>>, one struct per area:
        geometry  WKB polygon, lon/lat, cut to the tile and simplified to a pixel of the tile
        kind      uint8, an index into the file's metadata `kinds` (what the audit found there: ghost, shift, ...)
        p         uint8, 255 for 1: the probability that the labels there are unreliable (kept for inspection, training does not use it)
        weights   list<uint8>, 255 for 1: the share of a pixel's loss that counts there, one per name in the metadata `channels`

The metadata of the file (parquet key/value) are JSON lists: `format` ("2"), `kinds` and `channels`. A channel is a loss of the
training (`interior`, `border`, `vector`): a reader takes the channels it knows by name, and counts a loss a file does not name in
full, so a new kind, or a new channel, can be added to the file without a change to the readers. Where areas overlap, the weights
of a loss multiply. The first format had a column `ignore` of polygons and no weights; readers count those as half.

An area costs about 100 bytes of geometry and a few of the rest; the file is compressed with zstd.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.base import Key

FILE = "ignore.parquet"
FORMAT = "2"
CHANNELS = ("interior", "border", "vector")  # the losses of the training, in the order of an area's weights
FULL = 255  # a weight and a probability are stored as uint8; this is 1

AREA = pa.struct([("geometry", pa.binary()), ("kind", pa.uint8()), ("p", pa.uint8()), ("weights", pa.list_(pa.uint8()))])
SCHEMA = pa.schema([("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("areas", pa.list_(AREA))])


class AreaRow(TypedDict):
    geometry: bytes
    kind: int
    p: int
    weights: list[int]


class TileRow(TypedDict):
    project_id: int
    tile_x: int
    tile_y: int
    areas: list[AreaRow]


@dataclass(frozen=True)
class Area:
    geometry: bytes  # WKB polygon, lon/lat
    kind: str
    p: float
    weights: tuple[float, ...]  # one per channel, in [0, 1]


def stored(x: float) -> int:
    return round(max(0.0, min(1.0, x)) * FULL)


def write_ignore(path: Path, tiles: Mapping[Key, Sequence[Area]], kinds: Sequence[str], channels: Sequence[str] = CHANNELS) -> int:
    """Write the areas of `tiles` (the tiles with none are left out) to `path`, in the order of the keys; returns the number of tiles."""
    keys = sorted(k for k, areas in tiles.items() if areas)
    rows = [
        {
            "project_id": k[0],
            "tile_x": k[1],
            "tile_y": k[2],
            "areas": [
                {"geometry": a.geometry, "kind": kinds.index(a.kind), "p": stored(a.p), "weights": [stored(w) for w in a.weights]} for a in tiles[k]
            ],
        }
        for k in keys
    ]
    metadata = {"format": FORMAT, "kinds": json.dumps(list(kinds)), "channels": json.dumps(list(channels))}
    table = pa.Table.from_pylist(rows, schema=SCHEMA).replace_schema_metadata(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    return len(keys)


def read_ignore(path: Path) -> dict[Key, list[Area]]:
    """The areas of a file of this format, by tile key (for tests and review; training reads the file by itself)."""
    kinds: list[str] = json.loads((pq.read_schema(path).metadata or {})[b"kinds"])
    rows: list[TileRow] = pq.read_table(path).to_pylist()
    return {
        (r["project_id"], r["tile_x"], r["tile_y"]): [Area(a["geometry"], kinds[a["kind"]], a["p"] / FULL, tuple(w / FULL for w in a["weights"])) for a in r["areas"]]
        for r in rows
    }
