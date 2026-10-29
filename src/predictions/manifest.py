"""The entries of a hub-format `manifest.json` (LundAISociety/hot-building-predictions): datasets, models, predictions."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import NotRequired, TypedDict

from predictions.model import PredictionModel


class DatasetEntry(TypedDict):
    repo: str
    revision: str
    label: str
    tiles: int
    commit: str | None


class ModelEntry(TypedDict):
    repo: str
    revision: str
    trained_on: str


class PredictionEntry(TypedDict):
    label: str
    model: str
    dataset: str
    channels: list[str]
    channel_names: NotRequired[dict[str, str]]
    file: str
    polygons: str
    metrics: NotRequired[dict[str, Mapping[str, object]]]  # by dataset key: the metrics file and a summary of its scores


class Manifest(TypedDict):
    format: int
    datasets: dict[str, DatasetEntry]
    models: dict[str, ModelEntry]
    predictions: dict[str, PredictionEntry]


def add_prediction(path: Path, *, dataset_key: str, dataset: DatasetEntry, model_id: str, model: PredictionModel, trained_on: str, prediction_id: str, label: str) -> None:
    """Add the dataset, the model and the prediction to the manifest at `path` (made if it is not there). Published entries are never changed: an id that exists is an error.
    `trained_on` is the key of a dataset in the manifest: the dataset run on, or another one you added to `datasets` by hand (a model trained on something that is not a version)."""
    manifest: Manifest = json.loads(path.read_text()) if path.exists() else {"format": 1, "datasets": {}, "models": {}, "predictions": {}}
    if prediction_id in manifest["predictions"]:
        raise SystemExit(f"{path}: prediction {prediction_id} exists; use a new id")
    if model_id in manifest["models"]:
        raise SystemExit(f"{path}: model {model_id} exists; use another --model-id")
    manifest["datasets"].setdefault(dataset_key, dataset)
    if trained_on not in manifest["datasets"]:
        raise SystemExit(f"{path}: --trained-on {trained_on} is not in `datasets`; add its entry (repo, revision, label, tiles) first")
    provenance = model.provenance()
    manifest["models"][model_id] = {"repo": provenance["repo"], "revision": provenance["revision"], "trained_on": trained_on}
    files = f"predictions/{prediction_id}/channels.parquet", f"predictions/{prediction_id}/polygons.parquet"
    if model.channel_names:  # its place in the entry is between `channels` and `file`
        manifest["predictions"][prediction_id] = {"label": label, "model": model_id, "dataset": dataset_key, "channels": list(model.channels),
                                                  "channel_names": dict(model.channel_names), "file": files[0], "polygons": files[1]}
    else:
        manifest["predictions"][prediction_id] = {"label": label, "model": model_id, "dataset": dataset_key, "channels": list(model.channels), "file": files[0], "polygons": files[1]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def add_metrics(path: Path, prediction_id: str, dataset_key: str, summary: Mapping[str, object]) -> bool:
    """Record a metrics file in the entry of `prediction_id`: `metrics[dataset_key]` is the file and a summary of its scores. True when the manifest has the prediction."""
    if not path.exists():
        return False
    manifest: Manifest = json.loads(path.read_text())
    if prediction_id not in manifest["predictions"]:
        return False
    manifest["predictions"][prediction_id].setdefault("metrics", {})[dataset_key] = summary
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return True
