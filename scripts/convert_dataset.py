"""Convert a dataset in the source layout (hotosm/vhr-building-segmentation: shards with image, mask and label_geojson) to
the layout of `pipeline.layout`.

Usage: uv run python scripts/convert_dataset.py SOURCE VERSION LABEL OUT [--commit SHA]
  SOURCE   hub:<repo>@<revision>, or a folder holding the source shards (*.parquet)
  VERSION  the version number, 0, 1, 2, ...
  OUT      writes OUT/manifest.json and OUT/tiles/part-XXXXX.parquet

Version 0 is this conversion of the original dataset; later versions come from `run-pipeline --full-dataset`. The source
has a row per tile with the project's name, country and imagery repeated on it, a `mask` (the labels rasterised, so
redundant) and the labels as one GeoJSON string; here the project data goes into the manifest once, the mask is not
read, and the labels become typed building pieces.
"""

import argparse
import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO

import pyarrow.parquet as pq

from inference.model import DATASET_REPO
from pipeline.layout import (
    add_tile_to_project,
    build_table,
    buildings_from_geojson,
    check_version,
    image_format,
    project_entry,
    write_version,
)

COLUMNS = ["project_id", "tile_x", "tile_y", "image", "label_geojson", "project_name", "country", "organisation", "imagery_url"]


def source_files(spec: str) -> Iterator[tuple[str, Callable[[], IO[bytes]]]]:
    if spec.startswith("hub:"):
        from huggingface_hub import HfApi, HfFileSystem

        repo, _, revision = spec[4:].partition("@")
        fs = HfFileSystem()
        names = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision or None)
        for name in sorted(n for n in names if n.startswith("data/") and n.endswith(".parquet")):
            yield name, lambda name=name: fs.open(f"datasets/{repo}@{revision}/{name}", "rb")
    else:
        for path in sorted(Path(spec).glob("*.parquet")):
            yield path.name, lambda path=path: path.open("rb")


def convert(spec: str):
    rows, projects, seen = [], {}, set()
    for name, opener in source_files(spec):
        split = Path(name).name.split("-")[0]
        with opener() as fh:
            for batch in pq.ParquetFile(fh).iter_batches(batch_size=500, columns=COLUMNS):
                for r in batch.to_pylist():
                    key = (r["project_id"], r["tile_x"], r["tile_y"])
                    if key in seen:
                        raise ValueError(f"duplicate tile {key}")
                    seen.add(key)
                    image = r["image"]["bytes"]
                    p = projects.setdefault(r["project_id"], project_entry(r["project_name"], r["country"], r["organisation"], r["imagery_url"]))
                    add_tile_to_project(p, r["tile_x"], r["tile_y"])
                    labels = buildings_from_geojson(json.loads(r["label_geojson"]), r["tile_x"], r["tile_y"])
                    rows.append(
                        {"project_id": key[0], "tile_x": key[1], "tile_y": key[2], "split": split, "image": image,
                         "image_format": image_format(image), "labels": labels}
                    )
        print(f"  read {name}: {len(rows)} tiles so far", flush=True)
    return build_table(rows), projects


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("version", type=int)
    parser.add_argument("label")
    parser.add_argument("out", type=Path)
    parser.add_argument("--commit", default=None, help="the commit the version was pushed as, once known")
    args = parser.parse_args()
    print(f"reading {args.source}", flush=True)
    table, projects = convert(args.source)
    manifest = write_version(table, projects, args.out, version=args.version, label=args.label, repo=DATASET_REPO, commit=args.commit)
    problems = check_version(args.out)
    print(f"{manifest['dataset']['tiles']} tiles, {len(projects)} projects:", "OK" if not problems else problems)
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
