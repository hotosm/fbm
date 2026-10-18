"""Run every step of `default_steps` over a dataset version and write the result as the next version.

Steps run in the order of `default_steps`; each one gets the buildings returned by the previous step. A tile is dropped
as soon as a step says so, and the remaining steps are skipped for it. Once the labels are moved, the cell steps of
`default_cell_steps` run over the z19 cells that several kept tiles share (`pipeline.cells`), and last the final steps
of `default_final_steps` over every kept tile, on the labels where they end up (`pipeline.final`).

Tiles are processed in chunks of `--batch`, the next chunk being read and decoded while the steps run on the current one. The tile files of the version run in parallel, one per process, on up to `--workers` processes (default: one per CPU).
No model runs: steps that need to know what a model sees read it from a prediction set (`pipeline.predictions`, picked with
`--predictions`), made beforehand with `make-predictions`.

`--dataset` is the dataset version to read: a folder in the layout of `pipeline.layout`, or `hub:<repo>@<revision>`
(default: the version pinned in `inference.model`; its tiles must be in the prediction set). Without `--split` every split is run. `--limit N` runs the first N
tiles of the split, `--sample N` runs N random tiles (seeded by `--seed`) of it, or of the whole dataset. `--steps a,b`
runs only those steps (by module name), e.g. `--steps nested` to test one cheaply.

Outputs in `--out` (default: outputs/pipeline), a dataset version in the layout of `pipeline.layout` made of the tiles
that were kept, ready for `scripts/upload_hf.py`:
  manifest.json, README.md   the version, numbered `--version` or one above the one that was read, and its dataset card
  tiles/<split>-<n>.parquet  the kept tiles with their final labels, one file per file of the version that was read
  realign.csv                the shift applied to each tile that has one, in metres (see `pipeline.realign`)
  refine.csv                 the buildings moved on from their tile's shift, and by how much (see `pipeline.refine`)
  stage/tiles/               the kept tiles as the steps left them, before the labels were moved; what a resumed run reuses
  results.csv                one row per tile that was run: project_id, tile_x, tile_y, dropped, dropped_by,
                             <step>_confidence..., <step>_info... (`<step>_info` is the step's `info` dict as JSON);
                             the dropped tiles are the ones missing from the version
  cells.csv                  every copy of every shared cell: key, split, dropped_by, and the cell steps' info as JSON
  final.csv                  one row per kept tile: key, the final steps' confidence and info as JSON
  ignore.parquet             the areas of tiles that training leaves out of the loss, where the labels likely miss a
                             building (`pipeline.steps.missing`): project_id, tile_x, tile_y, ignore (WKB, lon/lat)
A tile is identified by its key (project_id, tile_x, tile_y): the tile name repeats across projects.

The steps work on one tile at a time; once every tile is done, `pipeline.realign` moves the labels by the shifts the
`align_shift` step measured, one shift per building, and writes the final tile files. It also corrects single tiles
and buildings where the models of `pipeline.refine.ENSEMBLE` agree that their shift is wrong
(`refine.csv` lists the buildings). Then the cell steps run on those, and the final steps.

The labels are only cleaned in train and test. The validation split (`KEEP_AS_IS`) is the golden set, labels corrected
by hand, so none of this touches it: its tiles are copied to the version as they are, are not in `results.csv`, and are
neither moved nor dropped by the cell steps or the final steps. `--clean-validation` runs the steps on it as well, for a
version whose validation split is still the original labels (as up to v0.4).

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
import shutil
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pipeline.base import Step
from pipeline.cells import CellStep, run_cells
from pipeline.dataset import dataset
from pipeline.export import finish_version
from pipeline.final import run_final
from pipeline.layout import Dataset, build_table, to_pieces, write_part
from pipeline.predictions import PREDICTION_SET, PredictionSet
from pipeline.realign import realign
from pipeline.refine import Ensemble
from pipeline.steps.align_shift import AlignShift
from pipeline.steps.mexico_hurricane_filter import MexicoHurricaneFilter
from pipeline.steps.missing import Missing
from pipeline.steps.nested import nested
from pipeline.steps.nodata import nodata

KEEP_AS_IS = ("validation",)  # splits copied unchanged: the golden set's labels are corrected by hand


def default_steps(predictions: PredictionSet, projects: Mapping[int, Mapping[str, Any]]) -> list[Step]:
    """The steps in the order they run; the ones that compare with a model get its `predictions`, the ones that pick projects
    the `projects` of the dataset version that is read."""
    return [
        MexicoHurricaneFilter.for_projects(projects),  # first: a dropped tile costs nothing more
        nested,  # before align_shift, so the shift is measured on the labels that are kept
        AlignShift(predictions),
    ]


def default_cell_steps(predictions: PredictionSet) -> list[CellStep]:
    """The cell steps in the order they run, over the copies of a cell that the tiles' steps kept. None for now."""
    return []


def default_final_steps(predictions: PredictionSet) -> list[Step]:
    """The steps that run last, on every kept tile with its labels where they end up; `missing` compares them with `predictions`."""
    return [Missing(predictions), nodata]  # nodata last: a shift could otherwise move a label back onto the padding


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
                    {"project_id": meta.project_id, "tile_x": meta.tile_x, "tile_y": meta.tile_y, "image": tile.encoded, "labels": to_pieces(buildings, meta.tile_x, meta.tile_y)}
                )
    (out_dir / "results").mkdir(exist_ok=True)
    if kept:
        part = out_dir / "stage" / "tiles" / f"{name}.parquet"
        write_part(build_table(kept), part.with_suffix(".tmp"))
        os.replace(part.with_suffix(".tmp"), part)
    with (out_dir / "results" / f"{name}.tmp").open("w", newline="") as f:
        csv.writer(f).writerows([header, *results])
    os.replace(out_dir / "results" / f"{name}.tmp", out_dir / "results" / f"{name}.csv")
    return len(kept), len(results)


def _run_file_in_worker(source: str | None, rows: list[int], out_dir: Path, name: str, steps: list[Step], batch: int) -> tuple[int, int]:
    """`run_file` in a worker process, which opens the dataset itself rather than receiving it."""
    return run_file(dataset(source), rows, out_dir, name, steps, batch)


def copy_as_is(ds: Dataset, file: int, rows: list[int], tiles_dir: Path) -> None:
    """Write `rows` (global row numbers, all in tile file `file` of `ds`) to `tiles_dir` unchanged, under the file's name."""
    path = ds.file(ds.files[file]["path"])
    dest = tiles_dir / Path(ds.files[file]["path"]).name
    tiles_dir.mkdir(parents=True, exist_ok=True)
    start = int(ds._starts[file])
    if len(rows) == ds.files[file]["rows"]:
        shutil.copy2(path, dest)
    else:
        write_part(pq.read_table(path).take([r - start for r in rows]), dest)


def _write_results(out_dir: Path) -> None:
    """Write `results.csv` from the results of the finished files."""
    finished = sorted((out_dir / "results").glob("*.csv"))
    with (out_dir / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        for i, path in enumerate(finished):
            with path.open(newline="") as part:
                lines = list(csv.reader(part))
            writer.writerows(lines if i == 0 else lines[1:])


def run(
    out_dir: Path,
    steps: list[Step] | None = None,
    source: str | None = None,
    rows: Iterable[int] | None = None,
    batch: int = 64,
    cell_steps: list[CellStep] | None = None,
    workers: int | None = None,
    final_steps: list[Step] | None = None,
    version: float | None = None,
    keep_as_is: tuple[str, ...] = KEEP_AS_IS,
) -> dict[str, Any]:
    """Run the steps over `rows` (global row numbers of the dataset at `source`; default all) and write the next version
    to `out_dir`, skipping the tile files already finished there, on up to `workers` processes (default: one per CPU, 1
    runs in this process). Then move the labels (corrected against the ensemble of `pipeline.refine`), run `cell_steps` over
    the shared cells and `final_steps` over every kept tile. The version is numbered `version` (default: one above the one
    read). The splits in `keep_as_is` are copied unchanged. Returns the manifest."""
    ds = dataset(source)
    steps = default_steps(PredictionSet(), ds.projects) if steps is None else steps
    cell_steps = default_cell_steps(PredictionSet()) if cell_steps is None else cell_steps
    final_steps = default_final_steps(PredictionSet()) if final_steps is None else final_steps
    (out_dir / "stage" / "tiles").mkdir(parents=True, exist_ok=True)
    todo = ds.rows_by_file(range(len(ds)) if rows is None else sorted(rows))
    as_is = [(file, file_rows) for file, file_rows in todo if ds.files[file]["split"] in keep_as_is]
    todo = [(file, file_rows) for file, file_rows in todo if ds.files[file]["split"] not in keep_as_is]
    names = [Path(ds.files[file]["path"]).stem for file, _ in todo]
    pending = [(name, file_rows) for name, (_, file_rows) in zip(names, todo, strict=True) if not (out_dir / "results" / f"{name}.csv").exists()]
    pending_names, done = {name for name, _ in pending}, 0
    for name in names:
        if name not in pending_names:
            done += 1
            print(f"[{done}/{len(names)}] {name}: already done", flush=True)
    workers = min(workers or os.cpu_count() or 1, len(pending))
    if workers <= 1:
        for name, file_rows in pending:
            kept, total = run_file(ds, file_rows, out_dir, name, steps, batch)
            done += 1
            print(f"[{done}/{len(names)}] {name}: {kept}/{total} kept", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {name: pool.submit(_run_file_in_worker, source, file_rows, out_dir, name, steps, batch) for name, file_rows in pending}
            for name, future in futures.items():  # in file order; a worker's exception is raised here
                kept, total = future.result()
                done += 1
                print(f"[{done}/{len(names)}] {name}: {kept}/{total} kept", flush=True)
    _write_results(out_dir)
    print("moving the labels by the measured shifts", flush=True)
    print(realign(out_dir / "stage", out_dir, out_dir / "results.csv", Ensemble()), flush=True)
    print(f"{run_cells(out_dir, cell_steps)} tiles dropped by the cell steps", flush=True)
    _write_results(out_dir)  # the cell steps mark the tiles they dropped in the results of their files
    print(f"{run_final(out_dir, final_steps)} tiles changed by the final steps", flush=True)
    for file, file_rows in as_is:  # after the final steps, which would change them
        copy_as_is(ds, file, file_rows, out_dir / "tiles")
    if as_is:
        print(f"copied {sum(len(r) for _, r in as_is)} tiles of {', '.join(keep_as_is)} unchanged", flush=True)
    manifest = finish_version(out_dir, ds, [_name(s) for s in [*steps, *cell_steps, *final_steps]], version)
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
    parser.add_argument("--batch", type=int, default=64, help="Tiles per chunk")
    parser.add_argument("--workers", type=int, default=None, help="Processes running tile files in parallel (default: one per CPU)")
    parser.add_argument("--steps", default=None, help="Comma-separated step names to run (default: all of default_steps, default_cell_steps and default_final_steps)")
    parser.add_argument("--version", type=float, default=None, help="Number of the version written, e.g. 0.4 (default: one above the one read)")
    parser.add_argument("--clean-validation", action="store_true", help="Run the steps on the validation split too, instead of copying it unchanged")
    parser.add_argument("--predictions", default=PREDICTION_SET, help="Prediction set the steps compare the labels with (see pipeline.predictions)")
    args = parser.parse_args()
    ds = dataset(args.dataset)
    predictions = PredictionSet(args.predictions)
    steps, cell_steps, final_steps = default_steps(predictions, ds.projects), default_cell_steps(predictions), default_final_steps(predictions)
    if args.steps is not None:
        by_name = {_name(s): s for s in [*steps, *cell_steps, *final_steps]}
        unknown = set(args.steps.split(",")) - by_name.keys()
        if unknown:
            parser.error(f"unknown steps {sorted(unknown)}; available: {sorted(by_name)}")
        steps = [by_name[n] for n in args.steps.split(",") if by_name[n] in steps]
        cell_steps = [by_name[n] for n in args.steps.split(",") if by_name[n] in cell_steps]
        final_steps = [by_name[n] for n in args.steps.split(",") if by_name[n] in final_steps]
    rows = list(range(len(ds))) if args.split is None else [int(r) for r in ds.split_rows(args.split)]
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.sample is not None:
        rows = random.Random(args.seed).sample(rows, args.sample)
    run(args.out, steps=steps, source=args.dataset, rows=rows, batch=args.batch, cell_steps=cell_steps, final_steps=final_steps, workers=args.workers, version=args.version,
        keep_as_is=() if args.clean_validation else KEEP_AS_IS)


if __name__ == "__main__":
    main()
