"""`generate-predictions`: run a model over a dataset version and write the prediction set.

    uv run --with torch --with transformers generate-predictions \\
        --weights hub:LundAISociety/hot-models/v2/decoder.pt --id dataset-v2 --label "Dataset v2" --trained-on v2

A model other than the by-dataset decoders is named first (`generate-predictions asymmetric --id ...`, `generate-predictions unet ...`; the keys are those of `predictions.models`).
The dataset defaults to LundAISociety/hot-building-segmentation at v0.0 (`hub:<repo>@<revision>`, or a local folder in the layout of pipeline.layout). The files go to
`<out>/predictions/<id>/` and the entries to `<out>/manifest.json`, to be copied into a clone of LundAISociety/hot-building-predictions (run its check_manifest.py there).

The buildings of a single image (png/jpg, or a GeoTIFF) as GeoJSON, with the ONNX model, are `generate-predictions image <file>` (predictions.image).
The models need torch and friends, which this project does not depend on: add them with `uv run --with`, or run inside the environment the model comes with.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from huggingface_hub import HfApi

from pipeline.layout import Dataset, open_dataset
from predictions import image, regular
from predictions import models as models  # noqa: PLC0414  (importing it registers the models)
from predictions.format import SCHEMA_FILE, check_schema
from predictions.manifest import DatasetEntry, add_prediction
from predictions.model import REGISTRY, PredictionModel
from predictions.run import run, worker_pool
from predictions.score import (
    Labels,
    describe,
    load_benchmark,
    load_schema,
    polygon_settings,
    results,
    score_set,
    scorer_commit,
    tile_counts,
)
from predictions.strided import StridedStream
from predictions.tta import TRANSFORMS
from predictions.verify import verify

DEFAULT_DATASET = "hub:LundAISociety/hot-building-segmentation@v0.0"


def _parser(model_class: type[PredictionModel]) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--id", required=True, help="id of the prediction set: its folder under predictions/ and its key in the manifest")
    common.add_argument("--label", help="the name the viewer shows (default: the id)")
    common.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"dataset version to run on: a folder, or hub:<repo>@<revision> (default {DEFAULT_DATASET})",
    )
    common.add_argument("--out", type=Path, default=Path("outputs/predictions"), help="output folder (default outputs/predictions)")
    common.add_argument(
        "--sample",
        type=int,
        default=0,
        help="only this many tiles, spread over the dataset: a test run, the files then do not cover the dataset and no manifest entry is made",
    )
    common.add_argument("--batch", type=int, default=16, help="tiles per batch (default 16, a little faster on MPS than 32)")
    common.add_argument("--workers", type=int, default=8, help="processes making polygons")
    common.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    common.add_argument("--model-id", help="key of the model in the manifest (default: the id)")
    common.add_argument(
        "--trained-on", help="key of the dataset the model was trained on, in the manifest's `datasets` (default: the dataset it runs on)"
    )
    common.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="the benchmark to score the set on: its folder in a clone of the metrics repo (hot-metrics/benchmarks/<id>)",
    )
    common.add_argument(
        "--regularise",
        action="store_true",
        help="regular polygons: sub-pixel walls snapped square to each building's axis, round huts kept round, no overlaps (predictions.regular); without it the outlines are the simplified pixel outlines",
    )
    common.add_argument(
        "--tta",
        type=int,
        choices=sorted(TRANSFORMS),
        default=1,
        help="average the maps over this many turned and mirrored copies of each tile (predictions.tta); costs that many times the model's time; 1 is a single plain pass (default: 1; 2, the tile and its mirror, costs twice the time for no PQ on the VHR benchmark, 4 gains about 0.01)",
    )
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[common])
    model_class.add_arguments(parser)
    return parser


def _dataset_entry(dataset: Dataset, source: str) -> tuple[str, DatasetEntry]:
    """The key and the manifest entry of a hub dataset version (a manifest can only name those)."""
    if dataset.repo is None:
        raise SystemExit(
            f"{source} is a local folder, which a manifest cannot name: run on hub:<repo>@<revision>, or copy the files by hand"
        )
    revision = dataset.revision or "main"
    commit = HfApi().dataset_info(dataset.repo, revision=revision).sha
    return revision, {
        "repo": dataset.repo,
        "revision": revision,
        "label": dataset.manifest["dataset"]["label"],
        "tiles": len(dataset),
        "commit": commit,
    }


def _score(folder: Path, benchmark_folder: Path, model_id: str, workers: int) -> None:
    benchmark = load_benchmark(benchmark_folder)
    if (benchmark.root / "schema.json").exists():
        check_schema(benchmark.root / "schema.json")
    schema = load_schema(SCHEMA_FILE)
    scorer = scorer_commit(Path(__file__).resolve())  # before the long part: an unclean tree is refused at once
    print(f"scoring {folder.name} on the benchmark {benchmark.id} as {model_id}")
    report = score_set(folder, Labels(open_dataset(benchmark.dataset)), benchmark, model_id, workers)
    print(describe(report))
    content = results(
        benchmark,
        schema,
        tile_counts(benchmark, report.file),
        scorer=scorer,
        scored_at=date.today().isoformat(),
        settings=polygon_settings(folder),
    )
    out = benchmark.root / "models" / model_id / "results" / f"{benchmark.id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content, indent=1) + "\n")
    print(f"results in {out}")


def score_main(argv: list[str] | None = None) -> None:
    """`score-predictions`: score prediction sets that are already made on a benchmark of a local clone of the metrics repo: models/<model id>/tile_scores/ in it."""
    parser = argparse.ArgumentParser(prog="score-predictions", description=score_main.__doc__)
    parser.add_argument(
        "folders",
        nargs="+",
        type=Path,
        help="prediction folders, each with channels.parquet and polygons.parquet (outputs/predictions/<id>)",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="the benchmark folder in the clone of the metrics repo (hot-metrics/benchmarks/<id>)",
    )
    parser.add_argument("--model-id", help="the model's folder name in the model repo (default: the name of the prediction folder)")
    parser.add_argument("--workers", type=int, default=8, help="processes scoring tiles")
    args = parser.parse_args(argv)
    for folder in args.folders:
        print(folder)
        _score(folder, args.benchmark, args.model_id or folder.name, args.workers)


def main(argv: list[str] | None = None) -> None:
    given = sys.argv[1:] if argv is None else argv
    if given and given[0] == "image":
        image.main(given[1:])
        return
    key = given[0] if given and given[0] in REGISTRY else "by-dataset"
    args = _parser(REGISTRY[key]).parse_args(given[1:] if given and given[0] == key else given)
    model = REGISTRY[key].from_args(args)
    if args.regularise:
        model.regularise = regular.DEFAULT
    model.tta = args.tta
    with worker_pool(model, args.workers) as pool:  # before the dataset is opened: reading parquet starts threads
        dataset = open_dataset(args.dataset)
        stream = StridedStream(dataset, model, args.sample)
        report = run(model, stream, args.out, args.id, args.dataset, args.batch, args.workers, args.device, pool)
    print(
        f"{report.tiles} tiles, {report.polygons} polygons in {report.tiles_with_polygons} of them, {report.seconds / 60:.1f} min\n  {report.channels_file}\n  {report.polygons_file}"
    )
    problems = verify(report.channels_file.parent, stream, model)
    print("verified: the files match the dataset" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    if problems:
        raise SystemExit(1)
    if args.sample:
        print("a --sample run covers part of the dataset: no manifest entry written, not scored")
        return
    key, entry = _dataset_entry(dataset, args.dataset)
    manifest = args.out / "manifest.json"
    add_prediction(
        manifest,
        dataset_key=key,
        dataset=entry,
        model_id=args.model_id or args.id,
        model=model,
        trained_on=args.trained_on or key,
        prediction_id=args.id,
        label=args.label or args.id,
    )
    print(f"manifest entries in {manifest}")
    _score(report.channels_file.parent, args.benchmark, args.model_id or args.id, args.workers)
