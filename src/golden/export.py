"""A dataset version with the golden set as its validation split.

The accepted tiles of the golden set, with their corrected labels, are the validation split. Every other tile of the
old train and validation splits is train (the old validation tiles go back to training), and test is copied as it is.
The tiles come from the version the queue was sampled from, or from `base`: another version with the same tiles and
images (as v0.0 has for v0.3), so the golden set can go on a version whose other labels were not cleaned.
Images are copied as stored. A label drawn in the editor has no OSM id and gets a negative one, unique on its tile.
"""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from shapely.geometry import shape

from golden.sample import read_queue
from golden.tiles import parse_key
from pipeline.base import Building
from pipeline.export import write_card
from pipeline.layout import (
    DATASET_REPO,
    KEY,
    SCHEMA,
    Manifest,
    ProjectEntry,
    add_tile_to_project,
    check_version,
    open_dataset,
    project_entry,
    to_pieces,
    write_version,
)


def golden_labels(out: Path) -> dict[tuple[int, int, int], list[Building]]:
    """The corrected labels of every accepted tile of the golden set in `out`."""
    accepted: dict[tuple[int, int, int], list[Building]] = {}
    for path in sorted((out / "labels").glob("*.geojson")):
        fc = json.loads(path.read_text())
        if fc["properties"]["status"] != "accepted":
            continue
        drawn = 0
        buildings: list[Building] = []
        for f in fc["features"]:
            osm_id = f["properties"].get("osm_id")
            if not osm_id:
                drawn += 1
                osm_id = -drawn
            buildings.append(Building(int(osm_id), shape(f["geometry"])))
        accepted[parse_key(fc["properties"]["key"])] = buildings
    return accepted


def export(out: Path, to: Path, version: float, base: str | None = None) -> Manifest:
    """Write the version to `to`, made of the tiles of `base` (default: the version the queue was sampled from); returns its manifest."""
    _, meta = read_queue(out)
    ds = open_dataset(base or meta["dataset"])
    golden = golden_labels(out)
    if not golden:
        raise SystemExit(f"no accepted tiles in {out / 'labels'}")
    parts: dict[str, list[pa.Table]] = {"train": [], "validation": [], "test": []}
    for f in ds.files:
        table = pq.read_table(ds.file(f["path"]), schema=SCHEMA)
        if f["split"] == "test":
            parts["test"].append(table)
            continue
        keys = zip(*(table[k].to_pylist() for k in KEY), strict=True)
        is_golden = pa.array([k in golden for k in keys])
        parts["train"].append(table.filter(pa.array([not g for g in is_golden.to_pylist()])))
        rows = table.filter(is_golden).to_pylist()
        for r in rows:
            key = (r["project_id"], r["tile_x"], r["tile_y"])
            r["labels"] = to_pieces(golden[key], r["tile_x"], r["tile_y"])
        if rows:
            parts["validation"].append(pa.Table.from_pylist(rows, schema=SCHEMA))
    tables = {s: pa.concat_tables(t).sort_by([(k, "ascending") for k in KEY]) for s, t in parts.items() if t}
    if (found := len(tables.get("validation", []))) != len(golden):
        raise RuntimeError(f"{len(golden)} accepted tiles, but {found} of them are in the train or validation split of {base or meta['dataset']}")

    projects: dict[int, ProjectEntry] = {}
    for table in tables.values():
        for project_id, x, y in zip(*(table[k].to_pylist() for k in KEY), strict=True):
            info = ds.projects[project_id]
            p = projects.setdefault(project_id, project_entry(info["name"], info["country"], info["organisation"], info["imagery_url"]))
            add_tile_to_project(p, x, y)
    manifest = write_version(
        tables,
        projects,
        to,
        version=version,
        label=f"v{version} (validation: a golden set of {len(golden)} hand-corrected tiles)",
        repo=DATASET_REPO,
        derived_from={"version": ds.version, "steps": ["golden_set"]},
    )
    if problems := check_version(to):
        raise RuntimeError("the written version is not valid: " + "; ".join(problems))
    write_card(to, manifest)
    return manifest
