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

Given an `Ensemble` of prediction sets, `pipeline.refine` then corrects both where the models agree: a tile whose own
confident measurement fits them better than the smoothed shift keeps its own, and a single building moves on by a few
metres onto the building the models see.

A building whose shift is zero keeps its stored pieces exactly, and a file with no changed tile is copied as it is.
`realign.csv` in the output lists the shift of every tile that has one (`own` when it kept its own measurement), and
`refine.csv` the buildings that moved on from their tile's shift.
"""

import csv
import json
import math
import shutil
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely import wkb
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, Key
from pipeline.layout import (
    BUILDING,
    KEY,
    SCHEMA,
    Piece,
    clip_to_tile,
    to_pieces,
    write_part,
)
from pipeline.refine import (
    BuildingMove,
    Ensemble,
    Shift,
    building_moves,
    own_shifts,
    translate,
)
from pipeline.tile import tile_bounds, tile_x, tile_y

OWN_WEIGHT = 2.0  # a tile's own measurement against each neighbour's
MIN_EVIDENCE = 0.25  # the weight (sum of iou_after) the neighbourhood needs before its shift is believed


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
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
            info: dict[str, float] = json.loads(row["align_shift_info"]) if row.get("align_shift_info") else {}
            if info.get("iou_before") is None:
                continue
            out[(int(row["project_id"]), int(row["tile_x"]), int(row["tile_y"]))] = ((info["east_m"], info["north_m"]), info["iou_after"])
    return out


def smooth(measured: Mapping[Key, tuple[Shift, float]], keys: Collection[Key]) -> dict[Key, Shift]:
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


def _piece_area(piece: Piece) -> float:
    geometry: BaseGeometry = wkb.loads(piece["geometry"])
    return geometry.area


def realign(stage: Path, out: Path, results_csv: Path, ensemble: Ensemble | None = None) -> dict[str, int]:
    """Write the tile files of `stage/tiles` to `out/tiles` with the labels moved as described above; returns counts."""
    files = sorted((stage / "tiles").glob("*.parquet"))
    tiles: dict[Key, list[Piece]] = {}
    for path in files:
        for row in pq.read_table(path, columns=[*KEY, "labels"]).to_pylist():
            tiles[(row["project_id"], row["tile_x"], row["tile_y"])] = row["labels"]
    measured = measured_shifts(results_csv) if results_csv.exists() else {}
    shifts = smooth(measured, set(tiles))
    pieces: dict[tuple[int, int], list[tuple[Key, Piece]]] = defaultdict(list)  # (project, osm_id) -> its pieces
    for key, labels in tiles.items():
        for piece in labels:
            pieces[(key[0], piece["osm_id"])].append((key, piece))
    # every building whole, and its home: the tile holding most of it, whose shift it takes
    whole: dict[tuple[int, int], tuple[Key, BaseGeometry]] = {}
    for (project, osm_id), parts in pieces.items():
        home = parts[0][0] if len(parts) == 1 else max(parts, key=lambda kp: _piece_area(kp[1]))[0]
        geometry = shapely.union_all([wkb.loads(p["geometry"]) for _, p in parts]) if len(parts) > 1 else wkb.loads(parts[0][1]["geometry"])
        whole[(project, osm_id)] = (home, geometry)

    smoothed = dict(shifts)
    own: dict[Key, Shift] = {}
    if ensemble is not None:
        by_home: dict[Key, list[BaseGeometry]] = defaultdict(list)
        for home, geometry in whole.values():
            by_home[home].append(geometry)
        own = own_shifts(ensemble, shifts, measured, by_home)
        for key, own_shift in own.items():
            if own_shift == (0.0, 0.0):
                shifts.pop(key, None)
            else:
                shifts[key] = own_shift

    # every building where its tile's shift puts it: home tile, outline, and whether that moved it
    placed: dict[tuple[int, int], tuple[Key, BaseGeometry, bool]] = {}
    for building, (home, geometry) in whole.items():
        if (shift := shifts.get(home)) is not None:
            geometry = shapely.affinity.translate(geometry, *_degrees(shift, home[1], home[2]))
        placed[building] = (home, geometry, shift is not None)
    refined: dict[tuple[int, int], BuildingMove] = {}
    if ensemble is not None:
        # each building may also start where the smoothed shift or no shift would put it, as offsets from where it is
        starts: dict[tuple[int, int], list[Shift]] = {}
        back: dict[tuple[int, int], Shift] = {}
        for building, (home, _, _) in placed.items():
            now, before = shifts.get(home, (0.0, 0.0)), smoothed.get(home, (0.0, 0.0))
            starts[building] = [(a[0] - now[0], a[1] - now[1]) for a in {before, (0.0, 0.0)} - {now}]
            if home in own:  # its tile's shift was replaced: it may go back to the smoothed one
                back[building] = (before[0] - now[0], before[1] - now[1])
        refined = building_moves(ensemble, {b: (home, g) for b, (home, g, _) in placed.items()}, starts, back)

    removed: set[tuple[Key, int]] = set()
    added: dict[Key, list[Piece]] = defaultdict(list)
    moved = crossed = 0
    for (project, osm_id), parts in pieces.items():
        home, geometry, shifted = placed[(project, osm_id)]
        if (project, osm_id) in refined:
            geometry = translate(geometry, refined[(project, osm_id)].shift)
        elif not shifted:
            continue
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
        rewritten_labels = [
            [p for p in tiles[k] if (k, p["osm_id"]) not in removed] + sorted(added.get(k, []), key=lambda p: p["osm_id"])
            for k in keys
        ]
        table = table.set_column(table.schema.get_field_index("labels"), "labels", pa.array(rewritten_labels, type=pa.list_(BUILDING)))
        write_part(table.replace_schema_metadata(SCHEMA.metadata), out / "tiles" / path.name)
        rewritten += 1

    with (out / "realign.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "tile_x", "tile_y", "east_m", "north_m", "own"])
        writer.writerows([*key, *shift, key in own] for key, shift in sorted(shifts.items()))
    with (out / "refine.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "osm_id", "tile_x", "tile_y", "east_m", "north_m", "iou_before", "iou_after"])
        writer.writerows([*b, *placed[b][0][1:], *m.shift, m.iou_before, m.iou_after] for b, m in sorted(refined.items()))
    return {"tiles_with_shift": len(shifts), "tiles_own_shift": len(own), "buildings_moved": moved, "buildings_refined": len(refined),
            "across_tiles": crossed, "files_rewritten": rewritten}
