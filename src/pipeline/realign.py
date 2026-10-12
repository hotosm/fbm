"""Move the labels by the shifts `align_shift` measured, one shift per building.

A tile's own shift is a noisy estimate, and a building that crosses a tile border has a piece in each tile, so moving
each tile's pieces by that tile's shift tears such buildings apart. Instead, with every tile measured:

1. A tile's shift is the weighted median of the measured shifts of its project's tiles within one tile of it (itself
   counting double), each weighed by how well its labels then matched the model (`iou_after`). Misregistration comes
   from the imagery, so it changes slowly, and a tile with few buildings borrows from its neighbours. With too little
   evidence around, the shift is zero.
2. A building has one shift, that of the tile holding most of its area. Its pieces are joined, moved together, and cut
   to the tiles again, so a part that crosses a border moves into the neighbouring tile, as long as that tile is in the
   dataset.

A building whose shift is zero keeps its stored pieces exactly, and a file with no changed tile is copied as it is.
`realign.csv` in the output lists the smoothed shift of every tile that has one.
"""

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely import wkb

from pipeline.base import Building
from pipeline.layout import BUILDING, KEY, SCHEMA, clip_to_tile, to_pieces, write_part
from pipeline.tile import tile_bounds, tile_x, tile_y

OWN_WEIGHT = 2.0  # a tile's own measurement against each neighbour's
MIN_EVIDENCE = 0.25  # the weight (sum of iou_after) the neighbourhood needs before its shift is believed

Key = tuple[int, int, int]
Shift = tuple[float, float]  # east, north in metres


def weighted_median(values: list[float], weights: list[float]) -> float:
    """The smallest value with at least half of the total weight at or below it."""
    order = sorted(range(len(values)), key=values.__getitem__)
    half = sum(weights) / 2
    seen = 0.0
    for i in order:
        seen += weights[i]
        if seen >= half:
            return values[i]
    return values[order[-1]]


def measured_shifts(results_csv: Path) -> dict[Key, tuple[Shift, float]]:
    """(shift, weight) of every tile `align_shift` found evidence for, from the run's results.csv."""
    out: dict[Key, tuple[Shift, float]] = {}
    with results_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            info = json.loads(row["align_shift_info"]) if row.get("align_shift_info") else {}
            if info.get("iou_before") is None:
                continue
            out[(int(row["project_id"]), int(row["tile_x"]), int(row["tile_y"]))] = ((info["east_m"], info["north_m"]), info["iou_after"])
    return out


def smooth(measured: dict[Key, tuple[Shift, float]], keys: set[Key]) -> dict[Key, Shift]:
    """The shift of every tile in `keys` that has one: the weighted median over its 3 x 3 neighbourhood."""
    out: dict[Key, Shift] = {}
    for project, x, y in keys:
        near = [
            (shift, weight * (OWN_WEIGHT if dx == dy == 0 else 1.0))
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (found := measured.get((project, x + dx, y + dy)))
            for shift, weight in [found]
        ]
        if sum(w for _, w in near) < MIN_EVIDENCE:
            continue
        east = weighted_median([s[0] for s, _ in near], [w for _, w in near])
        north = weighted_median([s[1] for s, _ in near], [w for _, w in near])
        if east or north:
            out[(project, x, y)] = (east, north)
    return out


def _degrees(shift: Shift, x: int, y: int) -> tuple[float, float]:
    """A shift in metres as degrees at tile (x, y): the inverse of how align_shift converts pixels to metres."""
    _, south, _, north = tile_bounds(x, y)
    return shift[0] / (111_320 * math.cos(math.radians((south + north) / 2))), shift[1] / 110_540


def _piece_area(piece: dict[str, Any]) -> float:
    return float(shapely.area(wkb.loads(piece["geometry"])))


def realign(stage: Path, out: Path, results_csv: Path) -> dict[str, int]:
    """Write the tile files of `stage/tiles` to `out/tiles` with the labels moved as described above; returns counts."""
    files = sorted((stage / "tiles").glob("*.parquet"))
    tiles: dict[Key, list[dict[str, Any]]] = {}
    for path in files:
        for row in pq.read_table(path, columns=[*KEY, "labels"]).to_pylist():
            tiles[(row["project_id"], row["tile_x"], row["tile_y"])] = row["labels"]
    shifts = smooth(measured_shifts(results_csv), set(tiles)) if results_csv.exists() else {}

    pieces: dict[tuple[int, int], list[tuple[Key, dict[str, Any]]]] = defaultdict(list)  # (project, osm_id) -> its pieces
    for key, labels in tiles.items():
        for piece in labels:
            pieces[(key[0], piece["osm_id"])].append((key, piece))

    removed: set[tuple[Key, int]] = set()
    added: dict[Key, list[dict[str, Any]]] = defaultdict(list)
    moved = crossed = 0
    for (project, osm_id), parts in pieces.items():
        home = parts[0][0] if len(parts) == 1 else max(parts, key=lambda kp: _piece_area(kp[1]))[0]
        shift = shifts.get(home)
        if shift is None:
            continue
        dx, dy = _degrees(shift, home[1], home[2])
        geometry = shapely.affinity.translate(shapely.union_all([wkb.loads(p["geometry"]) for _, p in parts]), dx, dy)
        removed.update((key, osm_id) for key, _ in parts)
        west, south, east, north = geometry.bounds
        for x in range(tile_x(west), tile_x(east) + 1):
            for y in range(tile_y(north), tile_y(south) + 1):
                if (project, x, y) not in tiles or (cut := clip_to_tile(geometry, x, y)) is None:
                    continue
                added[(project, x, y)].extend(to_pieces([Building(osm_id, cut)], x, y))
        moved += 1
        crossed += len(parts) > 1

    changed = {key for key, _ in removed} | set(added)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    rewritten = 0
    for path in files:
        table = pq.read_table(path)
        keys = list(zip(*(table.column(k).to_pylist() for k in KEY), strict=True))
        if not changed.intersection(keys):
            shutil.copy2(path, out / "tiles" / path.name)
            continue
        labels = [
            [p for p in tiles[k] if (k, p["osm_id"]) not in removed] + sorted(added.get(k, []), key=lambda p: p["osm_id"])
            for k in keys
        ]
        table = table.set_column(table.schema.get_field_index("labels"), "labels", pa.array(labels, type=pa.list_(BUILDING)))
        write_part(table.replace_schema_metadata(SCHEMA.metadata), out / "tiles" / path.name)
        rewritten += 1

    with (out / "realign.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "tile_x", "tile_y", "east_m", "north_m"])
        writer.writerows([*key, *shift] for key, shift in sorted(shifts.items()))
    return {"tiles_with_shift": len(shifts), "buildings_moved": moved, "across_tiles": crossed, "files_rewritten": rewritten}
