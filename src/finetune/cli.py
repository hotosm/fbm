"""`finetune-benchmark`: fine-tune a published model on N labelled buildings of each project it has not seen, and score it on the rest of the project.

    uv run finetune-benchmark --weights hub:LundAISociety/hot-models/v1.1/decoder.pt \\
        --dataset hub:LundAISociety/hot-building-segmentation@v1.1 --polygons 50 100 200 300 450

For each project of `recipe.SPLIT` and each N: the decoder is fine-tuned on the shortest start of the project's pool with N labels, the step chosen by the loss on the
rest of the pool (`split`, `train`), predicts
the whole project strided (the pool's tiles are only the surroundings of the eval tiles), and the eval tiles are scored as in `predictions.score`. N = 0, the
published model as it is, is run first: the others are compared with it. Everything is local, under `<out>/<dataset revision>/`:

    projects/<project>/                    the pool and the eval part of a project (a dataset version in the pipeline.layout format, and pool.json)
    runs/<model>-p<N>/predictions/<project>/  the strided predictions; decoders/<project>/ the fine-tuned decoder with its losses
    models/<model>-p<N>/tile_scores/<project>.parquet  the counts of the eval tiles
    results/<model>-p<N>.json              the metrics of each project (`project=<id>`) and of all of them, with the interval of the difference to N = 0

A project, or a whole N, that is already scored is not run again. The watershed settings are the model's published ones (its postprocess.json), or `--threshold`.
"""

import argparse
import gc
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np

from finetune import recipe
from finetune.split import EVAL, Project, projects
from finetune.train import finetune
from pipeline.layout import Dataset, open_dataset
from pipeline.tile import tile_id
from predictions.format import SCHEMA_FILE
from predictions.model import add_threshold_argument
from predictions.models._common import Weights, fetch
from predictions.models.by_dataset import ByDataset
from predictions.run import run, worker_pool
from predictions.score import Benchmark, Json, Labels, load_schema, polygon_settings, results, score_set, scorer_commit, tile_counts
from predictions.strided import StridedStream

ALL = "eval"  # the id of the benchmark of the eval tiles of every project together


def _benchmark(root: Path, name: str, keys: list[tuple[int, int, int]]) -> Benchmark:
    """The eval tiles `keys` as a benchmark sliced by project, kept in memory; its tile scores go to `root/models/<model>/tile_scores/<name>.parquet`."""
    projects_of = np.array([p for p, _, _ in keys], np.int64)
    return Benchmark(
        folder=root / "benchmarks" / name,
        id=name,
        dataset="local",
        tiles=keys,
        tile_ids=[tile_id(x, y) for _, x, y in keys],
        projects=projects_of,
        attributes={"project": projects_of.astype(np.str_)},
    )


def _eval_keys(project: Project) -> list[tuple[int, int, int]]:
    dataset = Dataset(root=project.folder)
    keys = dataset.keys
    rows = dataset.split_rows(EVAL).tolist()
    xs, ys = keys["tile_x"].to_pylist(), keys["tile_y"].to_pylist()
    return [(project.id, int(xs[r]), int(ys[r])) for r in rows]


def _counts(benchmarks: dict[int, Benchmark], root: Path, run_id: str) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """The tile counts of a run on the eval tiles of every project, in the order of the projects."""
    return np.concatenate([tile_counts(b, root / "models" / run_id / "tile_scores" / f"{b.id}.parquet") for b in benchmarks.values()])


def main(argv: list[str] | None = None, *, scorer: str | None = None, checkpoint: Callable[[], None] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="finetune-benchmark", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="the published decoder: a file, or hub:<org>/<repo>/<path>[@revision]")
    parser.add_argument("--dataset", required=True, help="the dataset version whose projects are used: hub:<repo>@<revision> or a folder")
    parser.add_argument(
        "--polygons",
        type=int,
        nargs="+",
        required=True,
        help=f"labelled buildings to fine-tune on, per project (at most {recipe.POOL_POLYGONS}); 0 is run anyway",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/finetune"), help="output folder (default outputs/finetune)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    parser.add_argument("--workers", type=int, default=8, help="processes making polygons and scoring")
    parser.add_argument("--batch", type=int, default=16, help="tiles per prediction batch")
    add_threshold_argument(parser)
    args = parser.parse_args(argv)
    if any(not 0 <= n <= recipe.POOL_POLYGONS for n in args.polygons):
        parser.error(f"--polygons has to be between 0 and {recipe.POOL_POLYGONS}")
    scorer = (
        scorer if scorer is not None else scorer_commit(Path(__file__).resolve())
    )  # the launcher verifies the commit before shipping code
    base = ByDataset(fetch(args.weights), args.threshold)
    name = base.weights.subfolder or base.weights.path.parent.name
    print(f"{name}: watershed settings {base.watershed.settings()}")
    with worker_pool(
        base, args.workers
    ) as pool:  # before anything starts threads; the fine-tuned models find their buildings with the same settings
        dataset = open_dataset(args.dataset)
        root = args.out / ((dataset.revision or "main") if dataset.repo else Path(args.dataset).name)
        found = projects(dataset, root)
        benchmarks = {p.id: _benchmark(root, str(p.id), _eval_keys(p)) for p in found}
        for p in found:
            print(f"project {p.id}: pool of {len(p.pool)} tiles with {p.labels} labels, {len(benchmarks[p.id].tiles)} eval tiles")
        for polygons in sorted({0, *args.polygons}):
            run_id = f"{name}-p{polygons}"
            out = root / "results" / f"{run_id}.json"
            if out.exists():
                print(f"{run_id}: already scored, {out}")
                continue
            used: dict[str, Json] = {}
            for project in found:
                tiles = project.take(polygons)
                val = [tile for tile, _ in project.pool[len(tiles) :]] if tiles else []
                used[str(project.id)] = {
                    "tiles": len(tiles),
                    "labels": project.labels_in(len(tiles)),
                    "val_tiles": len(val),
                    "val_labels": project.labels - project.labels_in(len(tiles)) if val else 0,
                }
                if (root / "models" / run_id / "tile_scores" / f"{project.id}.parquet").exists():
                    continue
                print(f"{run_id}, project {project.id}: {used[str(project.id)]}")
                model = base
                if tiles:
                    trainee = ByDataset(base.weights, args.threshold)
                    trainee.load(args.device)
                    decoders = root / "runs" / run_id / "decoders" / str(project.id)
                    trained, step = finetune(trainee, project, tiles, val, decoders, args.out / "work")
                    print(f"{run_id}, project {project.id}: the decoder of step {step}")
                    del trainee
                    gc.collect()
                    model = ByDataset(Weights(trained, "unpublished", "local"), args.threshold)
                    if model.watershed.settings() != base.watershed.settings():
                        raise SystemExit(f"{trained}: other watershed settings than the published model's, which the polygon workers use")
                stream = StridedStream(Dataset(root=project.folder), model)
                report = run(
                    model, stream, root / "runs" / run_id, str(project.id), str(project.folder), args.batch, args.workers, args.device, pool
                )
                score_set(report.channels_file.parent, Labels(Dataset(root=project.folder)), benchmarks[project.id], run_id, args.workers)
                if checkpoint is not None:
                    checkpoint()
            everything = _benchmark(root, ALL, [k for b in benchmarks.values() for k in b.tiles])
            content = results(
                everything,
                load_schema(SCHEMA_FILE),
                _counts(benchmarks, root, run_id),
                None if polygons == 0 else _counts(benchmarks, root, f"{name}-p0"),
                scorer=scorer,
                scored_at=date.today().isoformat(),
                settings=polygon_settings(root / "runs" / run_id / "predictions" / str(found[0].id)),
            )
            method = content["method"]
            assert isinstance(method, dict)
            method["baseline"] = f"{name}-p0, the model before the fine-tune"
            content["finetune"] = {
                "model": args.weights,
                "dataset": args.dataset,
                "polygons": polygons,
                "per_project": used,
                "recipe": {
                    "pool_polygons": recipe.POOL_POLYGONS,
                    "seed": recipe.SEED,
                    "steps": recipe.STEPS,
                    "batch_size": recipe.BATCH_SIZE,
                    "learning_rate": recipe.LEARNING_RATE,
                    "weight_decay": recipe.WEIGHT_DECAY,
                    "early_val_steps": list(recipe.EARLY_VAL_STEPS),
                    "val_every": recipe.VAL_EVERY,
                    "patience": recipe.PATIENCE,
                },
            }
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(content, indent=1) + "\n")
            if checkpoint is not None:
                checkpoint()
            _report(content, run_id)
            print(f"results in {out}")


def _report(content: dict[str, Json], run_id: str) -> None:
    slices = content["slices"]
    assert isinstance(slices, dict)
    names = ("pq", "sq", "rq", "precision", "recall", "px_iou")
    print(f"{run_id}\n  {'slice':<16}{'tiles':>6}" + "".join(f"{n:>11}" for n in names))
    for key, entry in slices.items():
        assert isinstance(entry, dict)
        values = [entry[n] for n in names]
        cells = "".join(f"{v['value']:>11.4f}" if isinstance(v, dict) and isinstance(v["value"], float) else f"{'-':>11}" for v in values)
        print(f"  {key:<16}{entry['tiles']:>6}{cells}")
