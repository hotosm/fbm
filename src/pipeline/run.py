"""Run every step in `STEPS` over a split.

Steps run in the order of `STEPS`; each one gets the GeoJSON returned by the previous step. A tile is dropped
as soon as a step says so, and the remaining steps are skipped for it.

Tiles are processed in chunks of `--batch`. Before a chunk, every step that has a `prefetch(images, metas)`
attribute is called with the chunk's images, so steps can batch expensive work such as model inference.

`--sample N` runs on N random tiles (seeded by `--seed`) instead of the whole split.

`--full-dataset` runs on every split and then exports the result as a copy of the HF dataset with the cleaned
labels (see `pipeline.export`), ready to upload with `hf upload <repo> <out>/hf --repo-type dataset`.

Outputs in `--out`:
  results.csv   one row per tile: index, tile_id, dropped, dropped_by, <step>_confidence..., <step>_info...
                (`index` is the row number in the split; `<step>_info` is the step's `info` dict as JSON)
  labels.jsonl  final GeoJSON for every kept tile: {"index", "tile_id", "geojson"}
With `--full-dataset` (default out: outputs/full_dataset) these go in `<out>/<split>/`, plus the export in `<out>/hf/`.
"""

import argparse
import csv
import itertools
import json
import random
from pathlib import Path

from pipeline.base import Step
from pipeline.dataset import iter_tiles, split_size
from pipeline.export import export_split, write_card
from pipeline.steps.align_shift import align_shift

SPLITS = ("train", "validation", "test")

STEPS: list[Step] = [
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
) -> None:
    names = [_name(s) for s in steps]
    out_dir.mkdir(parents=True, exist_ok=True)
    n_kept = n_total = 0
    with (out_dir / "results.csv").open("w", newline="") as f_csv, (out_dir / "labels.jsonl").open("w") as f_labels:
        writer = csv.writer(f_csv)
        writer.writerow(["index", "tile_id", "dropped", "dropped_by", *(f"{n}_confidence" for n in names), *(f"{n}_info" for n in names)])
        for chunk in itertools.batched(iter_tiles(split, limit=limit, indices=indices), batch):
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
                writer.writerow([meta.index, meta.tile_id, bool(dropped_by), dropped_by, *confidences, *infos])
                if not dropped_by:
                    f_labels.write(json.dumps({"index": meta.index, "tile_id": meta.tile_id, "geojson": geojson}) + "\n")
                    n_kept += 1
                n_total += 1
            f_csv.flush()
            f_labels.flush()
            print(f"{n_total} tiles, {n_kept} kept", end="\r", flush=True)
    print(f"\n{n_kept}/{n_total} kept; wrote {out_dir}")


def run_full_dataset(out_dir: Path, batch: int = 64) -> None:
    """Run every split, then export the kept tiles with their final labels to `out_dir/hf`."""
    for split in SPLITS:
        print(f"== {split}")
        run(split, out_dir / split, batch=batch)
    sizes = {split: export_split(split, out_dir / split / "labels.jsonl", out_dir / "hf") for split in SPLITS}
    write_card(out_dir / "hf", sizes)
    print(f"exported {sizes} to {out_dir / 'hf'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", type=Path, default=None, help="Output dir (default: outputs/pipeline_<split>)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample", type=int, default=None, help="Run on this many random tiles")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --sample")
    parser.add_argument("--batch", type=int, default=64, help="Tiles per chunk (for prefetch)")
    parser.add_argument("--full-dataset", action="store_true", help="Run every split and export an HF dataset")
    args = parser.parse_args()
    if args.full_dataset:
        if args.limit is not None or args.sample is not None:
            parser.error("--full-dataset runs every tile; it can't be combined with --limit or --sample")
        run_full_dataset(args.out or Path("outputs/full_dataset"), batch=args.batch)
        return
    indices = None
    if args.sample is not None:
        indices = sorted(random.Random(args.seed).sample(range(split_size(args.split)), args.sample))
    out = args.out or Path(f"outputs/pipeline_{args.split}")
    run(args.split, out, limit=args.limit, batch=args.batch, indices=indices)


if __name__ == "__main__":
    main()
