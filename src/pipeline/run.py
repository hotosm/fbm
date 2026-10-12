"""Run every step in `STEPS` over a dataset version and write the result as the next version.

Steps run in the order of `STEPS`; each one gets the buildings returned by the previous step. A tile is dropped
as soon as a step says so, and the remaining steps are skipped for it.

Tiles are processed in chunks of `--batch`, the next chunk being read and decoded while the steps run on the current one.
Before a chunk, every step that has a `prefetch(images, buildings, metas)` attribute is called with the chunk's images and
buildings, so steps can batch expensive work such as model inference.

`--dataset` is the dataset version to read: a folder in the layout of `pipeline.layout`, or `hub:<repo>@<revision>`
(default: the version pinned in `inference.model`). Without `--split` every split is run. `--limit N` runs the first N
tiles of the split, `--sample N` runs N random tiles (seeded by `--seed`) of it, or of the whole dataset. `--steps a,b`
runs only those steps (by module name), e.g. `--steps image_quality` to test one cheaply.

Once every tile file is written, `CELL_STEPS` run over the z19 cells that several kept tiles share (`pipeline.cells`).

Outputs in `--out` (default: outputs/pipeline), a dataset version in the layout of `pipeline.layout` made of the tiles
that were kept, ready for `scripts/upload_hf.py`:
  manifest.json, README.md   the version, numbered one above the one that was read, and its dataset card
  tiles/<split>-<n>.parquet  the kept tiles with their final labels, one file per file of the version that was read
  results.csv                one row per tile that was run: project_id, tile_x, tile_y, dropped, dropped_by,
                             <step>_confidence..., <step>_info... (`<step>_info` is the step's `info` dict as JSON);
                             the dropped tiles are the ones missing from the version
  cells.csv                  every copy of every shared cell: key, split, dropped_by, and the cell steps' info as JSON
A tile is identified by its key (project_id, tile_x, tile_y): the tile name repeats across projects.

A run takes a while on the whole dataset, so it can be resumed: a file of the version that was read is finished when its
`results/<file>.csv` exists, and a run started again with the same `--out` skips those. Delete `--out` to start over,
for instance after changing a step.
"""

import argparse
import csv
import itertools
import json
import os
import random
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from pipeline.base import Step
from pipeline.cells import CellStep, run_cells
from pipeline.dataset import dataset
from pipeline.export import finish_version
from pipeline.layout import Dataset, build_table, to_pieces, write_part
from pipeline.steps.align_shift import align_shift
from pipeline.steps.best_copy import best_copy
from pipeline.steps.dedup import dedup
from pipeline.steps.image_quality import image_quality
from pipeline.steps.nested import nested

STEPS: list[Step] = [
    image_quality,
    nested,  # before dedup: geometry only, and a removed sliver is no duplicate pair for dedup to run the model on
    dedup,  # before align_shift: it reads the maps that align_shift's prefetch made, which align_shift then takes
    align_shift,
]
CELL_STEPS: list[CellStep] = [
    best_copy,
]


def _name(step: Step | CellStep) -> str:
    return step.__module__.rsplit(".", 1)[-1]


def _ahead[T](items: Iterable[T]) -> Iterator[T]:
    """`items`, with the next one already being produced on another thread while the caller works on the current one. The
    dataset reader and the image decoding release the GIL, so reading a chunk overlaps with running the steps on the last."""
    it = iter(items)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(next, it, None)
        while (item := pending.result()) is not None:
            pending = pool.submit(next, it, None)
            yield item


def run_file(ds: Dataset, rows: list[int], out_dir: Path, name: str, steps: list[Step], batch: int) -> tuple[int, int]:
    """Run the steps over `rows` (all in one tile file of `ds`) and write the kept tiles as `tiles/<name>.parquet` and
    the results as `results/<name>.csv`, the latter last since it marks the file as finished. Returns (kept, total)."""
    names = [_name(s) for s in steps]
    header = ["project_id", "tile_x", "tile_y", "dropped", "dropped_by", *(f"{n}_confidence" for n in names), *(f"{n}_info" for n in names)]
    kept, results = [], []
    for chunk in _ahead(itertools.batched(ds.tiles(rows), batch)):
        for step in steps:
            if prefetch := getattr(step, "prefetch", None):
                prefetch([t.image for t in chunk], [t.buildings for t in chunk], [t.meta for t in chunk])
        for tile in chunk:
            buildings, meta = tile.buildings, tile.meta
            confidences: list[float | str] = []
            infos: list[str] = []
            dropped_by = ""
            for step_name, step in zip(names, steps, strict=True):
                result = step(tile.image, buildings, meta)
                buildings = result.buildings
                confidences.append(result.confidence)
                infos.append(json.dumps(result.info))
                if result.drop:
                    dropped_by = step_name
                    break
            confidences += [""] * (len(steps) - len(confidences))
            infos += [""] * (len(steps) - len(infos))
            results.append([*meta.key, bool(dropped_by), dropped_by, *confidences, *infos])
            if not dropped_by:
                kept.append(
                    {"project_id": meta.project_id, "tile_x": meta.tile_x, "tile_y": meta.tile_y, "split": tile.split,
                     "image": tile.encoded, "labels": to_pieces(buildings, meta.tile_x, meta.tile_y)}
                )
    (out_dir / "results").mkdir(exist_ok=True)
    if kept:
        part = out_dir / "tiles" / f"{name}.parquet"
        write_part(build_table(kept), part.with_suffix(".tmp"))
        os.replace(part.with_suffix(".tmp"), part)
    with (out_dir / "results" / f"{name}.tmp").open("w", newline="") as f:
        csv.writer(f).writerows([header, *results])
    os.replace(out_dir / "results" / f"{name}.tmp", out_dir / "results" / f"{name}.csv")
    return len(kept), len(results)


def run(
    out_dir: Path,
    steps: list[Step] = STEPS,
    source: str | None = None,
    rows: Iterable[int] | None = None,
    batch: int = 64,
    cell_steps: list[CellStep] = CELL_STEPS,
) -> dict[str, Any]:
    """Run the steps over `rows` (global row numbers of the dataset at `source`; default all) and write the next version
    to `out_dir`, skipping the tile files already finished there. Then run `cell_steps` over the shared cells. Returns
    the manifest."""
    ds = dataset(source)
    (out_dir / "tiles").mkdir(parents=True, exist_ok=True)
    todo = ds.rows_by_file(range(len(ds)) if rows is None else sorted(rows))
    for number, (file, file_rows) in enumerate(todo, 1):
        name = Path(ds.files[file]["path"]).stem
        if (out_dir / "results" / f"{name}.csv").exists():
            print(f"[{number}/{len(todo)}] {name}: already done", flush=True)
            continue
        kept, total = run_file(ds, file_rows, out_dir, name, steps, batch)
        print(f"[{number}/{len(todo)}] {name}: {kept}/{total} kept", flush=True)
    print(f"{run_cells(out_dir, cell_steps)} tiles dropped by the cell steps", flush=True)
    finished = sorted((out_dir / "results").glob("*.csv"))
    with (out_dir / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        for i, path in enumerate(finished):
            with path.open(newline="") as part:
                lines = list(csv.reader(part))
            writer.writerows(lines if i == 0 else lines[1:])
    manifest = finish_version(out_dir, ds, [_name(s) for s in [*steps, *cell_steps]])
    print(f"wrote version {manifest['dataset']['version']} ({manifest['dataset']['tiles']} tiles kept) to {out_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default=None, help="Run only this split (default: all)")
    parser.add_argument("--dataset", default=None, help="Dataset version to read: a folder or hub:<repo>@<revision> (default: pinned)")
    parser.add_argument("--out", type=Path, default=Path("outputs/pipeline"), help="Output dir")
    parser.add_argument("--limit", type=int, default=None, help="Run the first N tiles")
    parser.add_argument("--sample", type=int, default=None, help="Run N random tiles")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --sample")
    parser.add_argument("--batch", type=int, default=64, help="Tiles per chunk (for prefetch)")
    parser.add_argument("--steps", default=None, help="Comma-separated step names to run (default: all of STEPS)")
    args = parser.parse_args()
    steps, cell_steps = STEPS, CELL_STEPS
    if args.steps is not None:
        by_name = {_name(s): s for s in [*STEPS, *CELL_STEPS]}
        unknown = set(args.steps.split(",")) - by_name.keys()
        if unknown:
            parser.error(f"unknown steps {sorted(unknown)}; available: {sorted(by_name)}")
        steps = [by_name[n] for n in args.steps.split(",") if by_name[n] in STEPS]
        cell_steps = [by_name[n] for n in args.steps.split(",") if by_name[n] in CELL_STEPS]
    ds = dataset(args.dataset)
    rows = list(range(len(ds))) if args.split is None else [int(r) for r in ds.split_rows(args.split)]
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.sample is not None:
        rows = random.Random(args.seed).sample(rows, args.sample)
    run(args.out, steps=steps, source=args.dataset, rows=rows, batch=args.batch, cell_steps=cell_steps)


if __name__ == "__main__":
    main()
