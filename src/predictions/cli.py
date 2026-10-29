"""`make-predictions`: run a model over a dataset version and write the prediction set.

    uv run --with torch --with transformers make-predictions by-dataset \\
        --weights hub:LundAISociety/dinov3-building-segmenter-by-dataset/v2/dinov3_decoder.pt --id dataset-v2 --label "Dataset v2" --trained-on v2

The dataset defaults to LundAISociety/hot-building-segmentation at v0.0 (`hub:<repo>@<revision>`, or a local folder in the layout of pipeline.layout). The files go to
`<out>/predictions/<id>/` and the entries to `<out>/manifest.json`, to be copied into a clone of LundAISociety/hot-building-predictions (run its check_manifest.py there).
The models need torch and friends, which this project does not depend on: add them with `uv run --with`, or run inside the environment the model comes with.
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

import predictions.models  # noqa: F401  # pyright: ignore[reportUnusedImport]  registers the models
from pipeline.layout import Dataset, open_dataset
from predictions import regular
from predictions.manifest import DatasetEntry, add_metrics, add_prediction
from predictions.model import REGISTRY
from predictions.run import run, worker_pool
from predictions.score import Labels, describe, label_dataset, label_source, score_set
from predictions.tiles import TileStream
from predictions.tta import TRANSFORMS
from predictions.verify import verify

DEFAULT_DATASET = "hub:LundAISociety/hot-building-segmentation@v0.0"


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--id", required=True, help="id of the prediction set: its folder under predictions/ and its key in the manifest")
    common.add_argument("--label", help="the name the viewer shows (default: the id)")
    common.add_argument("--dataset", default=DEFAULT_DATASET, help=f"dataset version to run on: a folder, or hub:<repo>@<revision> (default {DEFAULT_DATASET})")
    common.add_argument("--out", type=Path, default=Path("outputs/predictions"), help="output folder (default outputs/predictions)")
    common.add_argument("--sample", type=int, default=0, help="only this many tiles, spread over the dataset: a test run, the files then do not cover the dataset and no manifest entry is made")
    common.add_argument("--batch", type=int, default=16, help="tiles per batch (default 16, a little faster on MPS than 32)")
    common.add_argument("--workers", type=int, default=8, help="processes making polygons")
    common.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    common.add_argument("--model-id", help="key of the model in the manifest (default: the id)")
    common.add_argument("--trained-on", help="key of the dataset the model was trained on, in the manifest's `datasets` (default: the dataset it runs on)")
    common.add_argument("--labels", help="where the scores' labels come from: a version like v0.1, hub:<repo>@<revision>, or a folder (default: the newest version tag of the dataset)")
    common.add_argument("--regularise", action="store_true", help="regular polygons: sub-pixel walls snapped square to each building's axis, round huts kept round, no overlaps (predictions.regular); without it the outlines are the simplified pixel outlines")
    common.add_argument("--tta", type=int, choices=sorted(TRANSFORMS), default=1, help="average the maps over this many turned and mirrored copies of each tile (predictions.tta); costs that many times the model's time; 1 is a single plain pass (default: 1; 2, the tile and its mirror, costs twice the time for no PQ on the VHR benchmark, 4 gains about 0.01)")
    common.add_argument("--no-score", action="store_true", help="do not score the set against the labels (see predictions.score)")
    common.add_argument("--no-verify", action="store_true", help="skip reading the files back")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="model", required=True, metavar="MODEL")
    for key, cls in REGISTRY.items():
        summary = (cls.__doc__ or "").strip().splitlines()[0]
        cls.add_arguments(sub.add_parser(key, parents=[common], help=summary, description=cls.__doc__))
    return parser


def _dataset_entry(dataset: Dataset, source: str) -> tuple[str, DatasetEntry]:
    """The key and the manifest entry of a hub dataset version (a manifest can only name those)."""
    if dataset.repo is None:
        raise SystemExit(f"{source} is a local folder, which a manifest cannot name: run on hub:<repo>@<revision>, or copy the files by hand")
    revision = dataset.revision or "main"
    commit = HfApi().dataset_info(dataset.repo, revision=revision).sha
    return revision, {"repo": dataset.repo, "revision": revision, "label": dataset.manifest["dataset"]["label"], "tiles": len(dataset), "commit": commit}


def _score(folder: Path, labels: str | None, workers: int) -> None:
    dataset, key = label_dataset(labels)
    print(f"scoring {folder.name} against the labels of {key}")
    report = score_set(folder, Labels(dataset), key, label_source(dataset), workers)
    print(describe(report))
    manifest = folder.parent.parent / "manifest.json"
    if add_metrics(manifest, folder.name, key, report.summary(manifest.parent)):
        print(f"metrics entry in {manifest}")


def score_main(argv: list[str] | None = None) -> None:
    """`score-predictions`: score prediction sets that are already made against a dataset version: metrics/<id>/<version>.parquet next to predictions/, one file per pair."""
    parser = argparse.ArgumentParser(prog="score-predictions", description=score_main.__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="prediction folders, each with channels.parquet and polygons.parquet (outputs/predictions/<id>)")
    parser.add_argument("--labels", help="a version like v0.1, hub:<repo>@<revision>, or a folder (default: the newest version tag of the dataset)")
    parser.add_argument("--workers", type=int, default=8, help="processes scoring tiles")
    args = parser.parse_args(argv)
    for folder in args.folders:
        print(folder)
        _score(folder, args.labels, args.workers)


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    model = REGISTRY[args.model].from_args(args)
    if args.regularise:
        model.regularise = regular.DEFAULT
    model.tta = args.tta
    with worker_pool(model, args.workers) as pool:  # before the dataset is opened: reading parquet starts threads
        dataset = open_dataset(args.dataset)
        stream = TileStream(dataset, args.sample)
        report = run(model, stream, args.out, args.id, args.dataset, args.batch, args.workers, args.device, pool)
    print(f"{report.tiles} tiles, {report.polygons} polygons in {report.tiles_with_polygons} of them, {report.seconds / 60:.1f} min\n  {report.channels_file}\n  {report.polygons_file}")
    if not args.no_verify:
        problems = verify(report.channels_file.parent, stream, model)
        print("verified: the files match the dataset" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
        if problems:
            raise SystemExit(1)
    if args.sample:
        print("a --sample run covers part of the dataset: no manifest entry written")
        if not args.no_score:
            _score(report.channels_file.parent, args.labels, args.workers)
        return
    key, entry = _dataset_entry(dataset, args.dataset)
    manifest = args.out / "manifest.json"
    add_prediction(manifest, dataset_key=key, dataset=entry, model_id=args.model_id or args.id, model=model, trained_on=args.trained_on or key, prediction_id=args.id, label=args.label or args.id)
    print(f"manifest entries in {manifest}")
    if not args.no_score:
        _score(report.channels_file.parent, args.labels, args.workers)
