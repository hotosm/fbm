"""Write a dataset version whose labels are changed in the tiles of some rows, and copy every other tile file as it is."""

import shutil
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.base import Building, Key
from pipeline.layout import Dataset, Piece, to_pieces, write_part
from pipeline.tile import tile_x, tile_y


def rewrite_labels(source: Dataset, rows: Sequence[int], after: Mapping[Key, Sequence[Piece]], out_dir: Path) -> None:
    """Copy `source`'s tile files to `out_dir`; in the tiles of `rows` the labels are `after[key]`."""
    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    by_file = dict(source.rows_by_file(sorted(rows)))
    for i, file in enumerate(source.files):
        source_path, dest = source.file(file["path"]), out_dir / file["path"]
        if i not in by_file:
            shutil.copy2(source_path, dest)
            continue
        table = pq.read_table(source_path)
        labels = table.column("labels").to_pylist()
        for row in by_file[i]:
            local = row - int(source.starts[i])
            labels[local] = after[(table["project_id"][local].as_py(), table["tile_x"][local].as_py(), table["tile_y"][local].as_py())]
        index = table.schema.get_field_index("labels")
        write_part(table.set_column(index, table.schema.field("labels"), pa.array(labels, table.schema.field("labels").type)), dest)


def without(tiles: Mapping[Key, Sequence[Piece]], osm_ids: Collection[int]) -> dict[Key, list[Piece]]:
    """The pieces of the tiles (key -> its pieces) without the buildings of `osm_ids`, in every tile they are in."""
    return {key: [p for p in pieces if p["osm_id"] not in osm_ids] for key, pieces in tiles.items()}


def place(tiles: dict[Key, list[Piece]], project: int, building: Building) -> None:
    """Add the building to every tile of the project (a key of `tiles`) that it reaches, cut to the tile."""
    west, south, east, north = building.geometry.bounds
    for x in range(tile_x(west), tile_x(east) + 1):
        for y in range(tile_y(north), tile_y(south) + 1):
            if (project, x, y) in tiles:
                tiles[(project, x, y)].extend(to_pieces([building], x, y))
