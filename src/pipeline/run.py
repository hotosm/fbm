"""Fix the label shift of a few projects in a dataset version and write the result as the next version.

Reads `SOURCE`, a dataset version in the layout of `pipeline.layout` that has to be downloaded from Hugging Face first. Only the
tiles of the projects of `SHIFTS` change (`pipeline.steps.global_shift`); every tile file without a tile of those projects is copied
as it is, and the images are never decoded. The output in `build/_work/v<version>` is a dataset version in the layout of `pipeline.layout`,
ready for `upload-dataset`: manifest.json, README.md, tiles/<split>-<n>.parquet (the same files as in the version that was read)
and the ignore.parquet of that version, as it was. `compile-dataset` makes the next versions from it.

    uv run generate-dataset
"""

import argparse
import shutil
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub.errors import EntryNotFoundError

from pipeline.base import Key
from pipeline.dataset import dataset
from pipeline.export import finish_version
from pipeline.layout import Manifest, Piece, write_part
from pipeline.steps.global_shift import SHIFTS, shift_project

SOURCE = Path("build/_work/cleaned")  # what the hot map lists is the folders of build/, so the steps in between are kept out of it
BUILD = Path("build/_work")
VERSION = 1.0


def run(source: Path = SOURCE, build: Path = BUILD, version: float = VERSION) -> Manifest:
    """Write version `version` to `build/_work/v<version>`: the cleaned version in `source`, with the labels of the projects of `SHIFTS` moved. Its
    manifest says it comes from the version the cleaned one came from, by the steps of the cleaned one and the shift. Returns the manifest."""
    if not (source / "manifest.json").is_file():
        raise SystemExit(f"{source} not found: download that dataset version from Hugging Face first")
    ds = dataset(str(source))
    out_dir = build / f"v{version}"
    if missing := SHIFTS.keys() - ds.projects.keys():
        raise SystemExit(f"projects {sorted(missing)} are not in the dataset")
    projects = ds.keys.column("project_id").to_pylist()
    rows: list[int] = []
    after: dict[Key, list[Piece]] = {}
    for project, shift in SHIFTS.items():
        project_rows = [i for i, p in enumerate(projects) if p == project]
        before: dict[Key, Sequence[Piece]] = {(r["project_id"], r["tile_x"], r["tile_y"]): r["labels"] for r in ds.rows(project_rows)}
        moved = shift_project(before, shift)
        changed = sum(a != list(before[key]) for key, a in moved.items())
        print(f"project {project}: {len(before)} tiles, shift {shift} px (east, north), {changed} with other labels", flush=True)
        rows += project_rows
        after |= moved

    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    by_file = dict(ds.rows_by_file(sorted(rows)))
    for i, file in enumerate(ds.files):
        source_path, dest = ds.file(file["path"]), out_dir / file["path"]
        if i not in by_file:
            shutil.copy2(source_path, dest)
            continue
        table = pq.read_table(source_path)
        labels = table.column("labels").to_pylist()
        for row in by_file[i]:
            local = row - int(ds.starts[i])
            labels[local] = after[(table["project_id"][local].as_py(), table["tile_x"][local].as_py(), table["tile_y"][local].as_py())]
        index = table.schema.get_field_index("labels")
        write_part(table.set_column(index, table.schema.field("labels"), pa.array(labels, table.schema.field("labels").type)), dest)
        print(f"{file['path']}: {len(by_file[i])} tiles moved", flush=True)

    try:
        shutil.copy2(ds.file("ignore.parquet"), out_dir / "ignore.parquet")  # the areas training leaves out, as they were
    except (FileNotFoundError, EntryNotFoundError):
        pass
    came_from = ds.manifest["dataset"].get("derived_from", {"version": ds.version, "steps": []})
    manifest = finish_version(out_dir, ds, [*came_from["steps"], "global_shift"], version, came_from["version"])
    print(f"wrote version {manifest['dataset']['version']} ({manifest['dataset']['tiles']} tiles) to {out_dir}")
    return manifest


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run()


if __name__ == "__main__":
    main()
