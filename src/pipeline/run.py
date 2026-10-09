"""Run every step in `STEPS` over a split.

Steps run in the order of `STEPS`; each one gets the GeoJSON returned by the previous step. A tile is dropped
as soon as a step says so, and the remaining steps are skipped for it.

Tiles are processed in chunks of `--batch`. Before a chunk, every step that has a `prefetch(images, metas)`
attribute is called with the chunk's images, so steps can batch expensive work such as model inference.

`--dataset` is the dataset version to read: a folder in the layout of `pipeline.layout`, or `hub:<repo>@<revision>`
(default: the version pinned in `inference.model`).

`--sample N` runs on N random tiles (seeded by `--seed`) instead of the whole split. `--steps a,b` runs only those
steps (by module name), e.g. `--steps image_quality` to test one cheaply.

`--full-dataset` runs on every split (skipping a split already finished in `--out`, so an interrupted run resumes) and then writes the kept tiles with their final labels as the next version of
the dataset, in the same layout (see `pipeline.export`), ready to upload with `scripts/upload_hf.py`.

Outputs in `--out`:
  results.csv   one row per tile: project_id, tile_x, tile_y, dropped, dropped_by, <step>_confidence..., <step>_info...
                (`<step>_info` is the step's `info` dict as JSON)
  labels.jsonl  final GeoJSON for every kept tile: {"project_id", "tile_x", "tile_y", "geojson"}
  dropped/      the same two files for the dropped tiles only (labels as given to the dropping step), so the
                viewer can show them as source `local:<out>/dropped`
A tile is identified by its key (project_id, tile_x, tile_y): the tile name repeats across projects.
With `--full-dataset` (default out: outputs/full_dataset) these go in `<out>/<split>/`, plus the new version in `<out>/hf/`.
"""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

from pipeline.base import Step
from pipeline.dataset import iter_tiles, split_size
from pipeline.export import export_version
from pipeline.steps.align_shift import align_shift
from pipeline.steps.image_quality import image_quality

SPLITS = ("train", "validation", "test")

STEPS: list[Step] = [
    image_quality,
    align_shift,
]


def _name(step: Step) -> str:
    return step.__module__.rsplit(".", 1)[-1]


def run(
    split: str,
    out_dir: Path,
    steps: list[Step] = STEPS,
    limit: int | None = None,
    batch: int = 64,
    indices: list[int] | None = None,
    source: str | None = None,
) -> None:
    names = [_name(s) for s in steps]
    (out_dir / "dropped").mkdir(parents=True, exist_ok=True)
    n_kept = n_total = 0
    header = ["project_id", "tile_x", "tile_y", "dropped", "dropped_by", *(f"{n}_confidence" for n in names), *(f"{n}_info" for n in names)]
    with (
        (out_dir / "results.csv").open("w", newline="") as f_csv,
        (out_dir / "labels.jsonl").open("w") as f_labels,
        (out_dir / "dropped" / "results.csv").open("w", newline="") as f_dcsv,
        (out_dir / "dropped" / "labels.jsonl").open("w") as f_dlabels,
    ):
        writer, dwriter = csv.writer(f_csv), csv.writer(f_dcsv)
        writer.writerow(header)
        dwriter.writerow(header)
        for chunk in itertools.batched(iter_tiles(split, limit=limit, indices=indices, source=source), batch):
            for step in steps:
                if hasattr(step, "prefetch"):
                    step.prefetch([image for image, _, _ in chunk], [meta for _, _, meta in chunk])
            for image, geojson, meta in chunk:
                confidences: list[float | str] = []
                infos: list[str] = []
                dropped_by = ""
                for name, step in zip(names, steps, strict=True):
                    result = step(image, geojson, meta)
                    geojson = result.geojson
                    confidences.append(result.confidence)
                    infos.append(json.dumps(result.info))
                    if result.drop:
                        dropped_by = name
                        break
                confidences += [""] * (len(steps) - len(confidences))
                infos += [""] * (len(steps) - len(infos))
                row = [*meta.key, bool(dropped_by), dropped_by, *confidences, *infos]
                writer.writerow(row)
                line = json.dumps({"project_id": meta.project_id, "tile_x": meta.tile_x, "tile_y": meta.tile_y, "geojson": geojson}) + "\n"
                if dropped_by:
                    dwriter.writerow(row)
                    f_dlabels.write(line)
                else:
                    f_labels.write(line)
                    n_kept += 1
                n_total += 1
            for f in (f_csv, f_labels, f_dcsv, f_dlabels):
                f.flush()
            print(f"{n_total} tiles, {n_kept} kept", end="\r", flush=True)
    print(f"\n{n_kept}/{n_total} kept; wrote {out_dir}")


def run_full_dataset(out_dir: Path, steps: list[Step] = STEPS, batch: int = 64, source: str | None = None) -> None:
    """Run every split, then write the kept tiles with their final labels as the next dataset version to `out_dir/hf`."""
    for split in SPLITS:
        done = out_dir / split / "DONE"  # a split takes hours; one that finished is not run again after an interruption
        if done.exists():
            print(f"== {split} (already done)")
            continue
        print(f"== {split}")
        run(split, out_dir / split, steps=steps, batch=batch, source=source)
        done.write_text("")
    manifest = export_version(out_dir, out_dir / "hf", [_name(s) for s in steps], source=source)
    print(f"wrote version {manifest['dataset']['version']} ({manifest['dataset']['tiles']} tiles) to {out_dir / 'hf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset", default=None, help="Dataset version to read: a folder or hub:<repo>@<revision> (default: pinned)")
    parser.add_argument("--out", type=Path, default=None, help="Output dir (default: outputs/pipeline_<split>)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None, help="Run on this many random tiles")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --sample")
    parser.add_argument("--batch", type=int, default=64, help="Tiles per chunk (for prefetch)")
    parser.add_argument("--steps", default=None, help="Comma-separated step names to run (default: all of STEPS)")
    parser.add_argument("--full-dataset", action="store_true", help="Run every split and export an HF dataset")
    args = parser.parse_args()
    steps = STEPS
    if args.steps is not None:
        by_name = {_name(s): s for s in STEPS}
        unknown = set(args.steps.split(",")) - by_name.keys()
        if unknown:
            parser.error(f"unknown steps {sorted(unknown)}; available: {sorted(by_name)}")
        steps = [by_name[n] for n in args.steps.split(",")]
    if args.full_dataset:
        if args.limit is not None or args.sample is not None:
            parser.error("--full-dataset runs every tile; it can't be combined with --limit or --sample")
        run_full_dataset(args.out or Path("outputs/full_dataset"), steps=steps, batch=args.batch, source=args.dataset)
        return
    indices = None
    if args.sample is not None:
        indices = sorted(random.Random(args.seed).sample(range(split_size(args.split, args.dataset)), args.sample))
    out = args.out or Path(f"outputs/pipeline_{args.split}")
    run(args.split, out, steps=steps, limit=args.limit, batch=args.batch, indices=indices, source=args.dataset)


if __name__ == "__main__":
    main()
