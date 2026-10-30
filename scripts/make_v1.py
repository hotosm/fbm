"""Make version 1.0 from a cleaned version and the fAIr set.

Every tile of the cleaned version (a folder written by `generate-dataset`, whatever split it came from) becomes training data, except the
projects of `LEFT_OUT` and the ones that overlap the fAIr project `TRAIN_FROM_FAIR` takes into training (`OVERLAPS`: the same ground,
nearly the same imagery and labels). The tiles of [hotosm/fAIr-guru-td-buildings](https://huggingface.co/datasets/hotosm/fAIr-guru-td-buildings)
(all three of its splits) are converted to the layout of `pipeline.layout`: the project of `TRAIN_FROM_FAIR` joins the training data and
the rest is the validation split. No step runs on the fAIr tiles: their labels are cut to the tile and stored as they are.
The projects of the validation split must not be in the training data, or the validation would leak.

Usage: uv run python scripts/make_v1.py <cleaned folder> <out folder>
"""

# pyright: basic
# (pyarrow is used directly: the typed wrappers of pipeline.arrow describe only what the pipeline calls)
import argparse
import json
from collections.abc import Collection
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
from shapely.geometry import shape

from pipeline.base import Building
from pipeline.export import write_card
from pipeline.layout import (
    DATASET_REPO,
    KEY,
    SCHEMA,
    ProjectEntry,
    TileInput,
    add_tile_to_project,
    build_table,
    check_version,
    project_entry,
    to_pieces,
    write_version,
)

VERSION = 1.0
TRAIN_FROM_FAIR = frozenset({60363})  # Mapping for Buildings and Road - FreeTown (12,142 tiles): training data, not validation
OVERLAPS = frozenset({25317, 25020, 16822, 25880, 25878})  # the training projects on the same ground as 60363: FreeTown Drone Imagery (1,231 tiles), Coconut Farm (51), Kroo Bay (7, 5) and Cockle Bay 1 (10)
WEIGHTS = {  # project -> what training multiplies the loss of its samples by; the others count in full (weight 1)
    18571: 0.2, 18618: 0.25, 18604: 0.25,  # Myanmar Earthquake 2025
    29112: 0.25, 16698: 0.3333, 29081: 0.3333, 16722: 0.2,  # Peru
    34854: 0.3333,  # Caribbean Response Hurricane Melissa 2025, Cuba
}  # (29145, Tingo María, had 0.2 and is left out of the dataset)
DUPLICATES = frozenset({25879})  # Cockle Bay 2 - Dissolve Special Project: its one tile is pixel for pixel the one tile of 17569 (same labels), which stays
LEFT_OUT = frozenset({29145}) | OVERLAPS | DUPLICATES  # 29145: Mapatón Nacional Perú Tingo María Amazonía (1,396 tiles, the old test split), not wanted in training
FAIR_REPO = "hotosm/fAIr-guru-td-buildings"
FAIR_FILES = ("data/train-00000-of-00003.parquet", "data/train-00001-of-00003.parquet", "data/train-00002-of-00003.parquet",
              "data/validation-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")  # fmt: skip
FAIR_COLUMNS = ["tile_x", "tile_y", "project_id", "project_name", "country", "organisation", "imagery_url", "image", "label_geojson"]


def fair_buildings(label_geojson: str) -> list[Building]:
    """The buildings of a fAIr tile's `label_geojson`, a GeoJSON FeatureCollection in lon/lat."""
    out: list[Building] = []
    for feature in json.loads(label_geojson)["features"]:
        g = shape(feature["geometry"])
        if not g.is_valid:
            g = shapely.make_valid(g)
        out.append(Building(int(feature["properties"]["osm_id"]), g))
    return out


def without_projects(table: pa.Table, projects: Collection[int]) -> pa.Table:
    """`table` (with a `project_id` column) without the rows of `projects`."""
    return table.filter(pa.array(~np.isin(table["project_id"].to_numpy(), sorted(projects))))


def fair_tiles() -> tuple[pa.Table, pa.Table, dict[int, ProjectEntry]]:
    """The fAIr tiles as tables of the layout (sorted by key): the training ones (`TRAIN_FROM_FAIR`) and the validation ones, and their
    projects. Each of its splits is read in full."""
    train: list[TileInput] = []
    validation: list[TileInput] = []
    projects: dict[int, ProjectEntry] = {}
    for name in FAIR_FILES:
        pf = pq.ParquetFile(hf_hub_download(FAIR_REPO, name, repo_type="dataset"))
        for group in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(group, columns=FAIR_COLUMNS).to_pylist():
                x, y, project_id = r["tile_x"], r["tile_y"], r["project_id"]
                project = projects.setdefault(project_id, project_entry(r["project_name"], r["country"], r["organisation"], r["imagery_url"]))
                add_tile_to_project(project, x, y)
                row: TileInput = {"project_id": project_id, "tile_x": x, "tile_y": y, "image": r["image"]["bytes"], "labels": to_pieces(fair_buildings(r["label_geojson"]), x, y)}
                (train if project_id in TRAIN_FROM_FAIR else validation).append(row)
    return build_table(train), build_table(validation), projects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cleaned", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    cleaned = json.loads((args.cleaned / "manifest.json").read_text())
    train: pa.Table = pa.concat_tables([pq.read_table(args.cleaned / f["path"]) for f in cleaned["tile_files"]]).cast(SCHEMA)
    train = train.sort_by([(k, "ascending") for k in KEY])
    train = without_projects(train, LEFT_OUT)
    fair_train, validation, fair_projects = fair_tiles()
    train = pa.concat_tables([train, fair_train]).sort_by([(k, "ascending") for k in KEY])
    shared = {int(p) for p in cleaned["projects"] if int(p) not in LEFT_OUT} & {p for p in fair_projects if p not in TRAIN_FROM_FAIR}
    if shared:
        raise SystemExit(f"projects {sorted(shared)} are in both the training data and the validation set")

    projects = {int(k): v for k, v in cleaned["projects"].items() if int(k) not in LEFT_OUT} | fair_projects
    if unknown := WEIGHTS.keys() - projects.keys():
        raise SystemExit(f"WEIGHTS names projects that are not in the dataset: {sorted(unknown)}")
    for project_id, entry in projects.items():
        entry["weight"] = WEIGHTS.get(project_id, 1.0)
    derived = cleaned["dataset"]["derived_from"]
    manifest = write_version(
        {"train": train, "validation": validation},
        projects,
        out=args.out,
        version=VERSION,
        label=f"v{VERSION} (train: all splits of v{derived['version']} cleaned by {', '.join(derived['steps'])}, and fAIr project {', '.join(map(str, sorted(TRAIN_FROM_FAIR)))}; validation: the rest of {FAIR_REPO})",
        repo=DATASET_REPO,
        derived_from={"version": derived["version"], "steps": [*derived["steps"], f"projects {', '.join(map(str, sorted(LEFT_OUT)))} left out", f"fAIr project {', '.join(map(str, sorted(TRAIN_FROM_FAIR)))} added to train, the rest of {FAIR_REPO} is validation"]},
    )
    if problems := check_version(args.out):
        raise SystemExit("the written version is not valid: " + "; ".join(problems))
    ignore = pq.read_table(args.cleaned / "ignore.parquet")  # the `missing` step's areas, keyed by tile: all of them are train tiles now
    pq.write_table(without_projects(ignore, LEFT_OUT), args.out / "ignore.parquet")
    write_card(args.out, manifest)
    print(f"wrote version {VERSION}: {len(train)} train tiles, {len(validation)} validation tiles to {args.out}")


if __name__ == "__main__":
    main()
