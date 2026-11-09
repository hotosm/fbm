"""`ship-predictions`: models of the model repo, predicted strided on a dataset version, scored, and uploaded in the standard format.

    uv run --with torch --with transformers ship-predictions --dataset hub:LundAISociety/hot-building-segmentation@v1.1 --metrics ../hot-metrics [--models a,b,c]

For each model, one after the other (a model that is in the predictions repo's manifest is skipped, and the steps of one that stopped are kept in `<out>/<model>/`, so a run that is started again goes on):
  1. strided predictions with the settings the model was published with: `predictions/<model>/{channels,polygons}.parquet`
  2. its scores on every tile of the benchmark, in `<metrics>/models/<model>/`, uploaded to the metrics repo
  3. the prediction files uploaded to the predictions repo, then the manifest entry (it names the model repo's commit, so the model has to be there)
A model that fails is reported and left for the next run; the others go on. Where a model comes from is a `Source`: add one for a new kind of model, and its `PredictionModel` in `predictions/models/`.
"""

import argparse
import json
import shutil
import sys
import traceback
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

from pipeline.layout import Dataset, open_dataset
from predictions import models as models  # noqa: PLC0414  (importing it registers the models)
from predictions.format import SCHEMA_FILE
from predictions.manifest import DatasetEntry, Manifest, add_prediction
from predictions.model import REGISTRY, PredictionModel
from predictions.models._common import hf_hub_download
from predictions.run import run, worker_pool
from predictions.score import score_into, scorer_commit, write_benchmark
from predictions.strided import StridedStream
from predictions.verify import verify
from training import publish
from training.hot_worker.checkpoint import write_json
from training.hot_worker.config import parse_args
from training.hot_worker.runlog import RunLog
from training.sweep import sweep_model

DATASET_REPO = "LundAISociety/hot-building-segmentation"
AUTOMATIC_ANNOTATION: DatasetEntry = {  # what the U-Net of nilsho01 was trained on; not a version of ours
    "repo": "nilsho01/vhr-buildings-automatic-annotation",
    "revision": "main",
    "label": "Automatic annotation (18,557 filtered chips of the original dataset)",
    "tiles": 18557,
    "commit": "9578e8cbf5ca49ee879d7d28b92f6605e9aa1cc3",
}
MANIFEST_TRIES = 6  # to add an entry to a manifest that another queue is changing too
LEGACY_TAGS = {
    "v0": "v0.0",
    "v1": "v0.1",
}  # how the config.json of the first two models names the dataset: the tags were renamed afterwards
LEGACY: dict[str, str] = {  # models of the model repo that the code can no longer build, and why
    "v0.4.1-vit320-lite": "its decoder outputs at half size (decoder_out=half), a variant removed from the code",
}
REFERENCE_DATASET = "v0.0"  # of the references that were trained on the original dataset


class ModelFiles(Protocol):
    """What `catalogue` asks of the hub: the files of a repo."""

    def list_repo_files(self, repo_id: str) -> list[str]: ...


def log(*parts: object) -> None:
    print(*parts, flush=True)


def version_entry(api: HfApi, revision: str) -> DatasetEntry:
    """The manifest entry of a version (a tag) of our dataset."""
    manifest: dict[str, dict[str, str | int]] = json.loads(
        Path(hf_hub_download(DATASET_REPO, "manifest.json", revision, "dataset")).read_text()
    )
    return {
        "repo": DATASET_REPO,
        "revision": revision,
        "label": revision,
        "tiles": int(manifest["dataset"]["tiles"]),
        "commit": api.dataset_info(DATASET_REPO, revision=revision).sha,
    }


class Source(ABC):
    """A model of the model repo: how to build it, and what it was trained on."""

    def __init__(self, name: str, key: str, args: tuple[str, ...]) -> None:
        self.name, self.key, self.args = name, key, args  # key: of `predictions.model.REGISTRY`; args: its command-line options

    def model(self, settings: Mapping[str, float] | None = None) -> PredictionModel:
        """The model with the settings it was published with, those in `settings` (a sweep's result) changed."""
        model_class = REGISTRY[self.key]
        parser = argparse.ArgumentParser()
        model_class.add_arguments(parser)
        given = [f"--threshold={k}={v}" for k, v in (settings or {}).items()]
        return model_class.from_args(parser.parse_args([*self.args, *given]))

    @abstractmethod
    def trained_on(self, api: HfApi) -> DatasetEntry:
        """The dataset the model was trained on."""


class Trained(Source):
    """A model of ours, trained on a version of the dataset (`<name>/decoder.pt` and `config.json`, which names the version)."""

    def __init__(self, name: str) -> None:
        super().__init__(name, "by-dataset", ("--weights", f"hub:{publish.MODEL_REPO}/{name}/decoder.pt"))

    def trained_on(self, api: HfApi) -> DatasetEntry:
        config: dict[str, str | dict[str, str | None] | None] = json.loads(
            Path(hf_hub_download(publish.MODEL_REPO, f"{self.name}/config.json")).read_text()
        )
        given = config["dataset"]
        revision = given.get("revision") if isinstance(given, dict) else config.get("revision")
        repo = given["repo"] if isinstance(given, dict) else given
        if repo != DATASET_REPO or not isinstance(revision, str) or not revision:
            raise SystemExit(f"{self.name}: config.json does not say which version of {DATASET_REPO} it was trained on")
        return version_entry(api, LEGACY_TAGS.get(revision, revision))


class Reference(Source):
    """A model that is not ours to train: its trained-on dataset is given."""

    def __init__(self, name: str, key: str, args: tuple[str, ...], trained: DatasetEntry | str) -> None:
        super().__init__(name, key, args)
        self.trained = trained  # an entry, or the version of our dataset

    def trained_on(self, api: HfApi) -> DatasetEntry:
        return version_entry(api, self.trained) if isinstance(self.trained, str) else self.trained


REFERENCES: tuple[Reference, ...] = (
    Reference("unet", "unet", (), AUTOMATIC_ANNOTATION),
    Reference("hotv5", "hotv5", ("--weights", f"hub:{publish.MODEL_REPO}/hotv5/decoder.pt"), REFERENCE_DATASET),
    Reference("asym", "asymmetric", ("--weights", f"hub:{publish.MODEL_REPO}/asym/decoder.pt"), REFERENCE_DATASET),
)


def shipped_names() -> set[str]:
    """The models whose predictions are in the manifest of the predictions repo."""
    manifest: Manifest = json.loads(Path(hf_hub_download(publish.PREDICTIONS_REPO, "manifest.json", None, "dataset")).read_text())
    return set(manifest["predictions"])


def catalogue(api: ModelFiles) -> dict[str, Source]:
    """Every model of the model repo that can be run, in the order they are shipped: the references, then ours, the newest recipes first."""
    files = set(api.list_repo_files(publish.MODEL_REPO))
    found: dict[str, Source] = {r.name: r for r in REFERENCES if f"{r.name}/decoder.pt" in files or not r.args}
    ours = sorted(
        {f.split("/")[0] for f in files if f.endswith("/decoder.pt")} - set(found) - set(LEGACY),
        key=lambda n: (not n.startswith("v1."), n),
        reverse=False,
    )
    return {**found, **{n: Trained(n) for n in ours}}


class Shipper:
    """Ships models of one dataset version: the benchmark and labels are opened once."""

    def __init__(
        self, dataset: str, metrics: Path, out: Path, workers: int, device: str | None, scorer: str, publish_to_hub: bool = True
    ) -> None:
        self.api, self.spec, self.metrics, self.out, self.workers, self.device = HfApi(), dataset, metrics, out, workers, device
        self.scorer = scorer  # the commit of the code that scores: a pod has no git, so it is given
        self.publish = publish_to_hub  # False: a check run, which predicts and scores and leaves the hub alone
        self.dataset: Dataset = open_dataset(dataset)
        self.revision = str(self.dataset.manifest["dataset"]["revision"])
        repo = str(self.dataset.manifest["dataset"]["repo"])
        self.entry: DatasetEntry = {
            "repo": repo,
            "revision": self.revision,
            "label": self.revision,
            "tiles": len(self.dataset),
            "commit": self.api.dataset_info(repo, revision=self.revision).sha,
        }
        self.benchmark = metrics / "benchmarks" / self.revision
        if not (
            self.benchmark / "benchmark.json"
        ).exists():  # a benchmark is never changed: the hub's has the same tiles, and the first model uploads it only when the hub has none
            shutil.copy(SCHEMA_FILE, metrics / "schema.json")
            write_benchmark(
                self.dataset,
                self.benchmark,
                f"Lund AI Society {self.revision}",
                f"Dataset {self.revision}, sliced by split (with held-out: validation and test together) and country.",
            )

    def tuned(self, source: Source, work: Path) -> dict[str, float]:
        """The postprocessing settings the strided sweep finds on training tiles of the dataset version (never on the validation or the test split), as production does after a training.
        Kept in `<out>/<model>.settings.json`, with what the sweep found, so a run that stopped does not sweep again."""
        kept = self.out / f"{source.name}.settings.json"
        if kept.exists():
            return json.loads(kept.read_text())["thresholds"]
        model = source.model()
        model.load(self.device)
        config = parse_args(
            [DATASET_REPO, "--revision", self.revision, "--context", "none", "--procs", str(self.workers), "--work", str(self.out / "hf")]
        )
        work.mkdir(parents=True, exist_ok=True)
        found, own = sweep_model(model, config, RunLog(work))
        write_json(kept, {"thresholds": own, "sweep_px": model.grid, **found.record})  # the record has numpy numbers in it
        return own

    def ship(self, source: Source) -> None:
        name = source.name
        work = self.out / name
        trained = source.trained_on(self.api)
        model = source.model(self.tuned(source, work) if not (work / "generated").exists() else self.settings_kept(name))
        log(f"== {name}: {model.key}, trained on {trained['label']}")
        folder = work / "predictions" / name
        if not (work / "generated").exists():
            with worker_pool(model, self.workers) as pool:  # before the dataset is read again
                stream = StridedStream(self.dataset, model)
                report = run(model, stream, work, name, self.spec, 16, self.workers, self.device, pool)
            if problems := verify(report.channels_file.parent, stream, model):
                raise RuntimeError("; ".join(problems))
            (work / "generated").touch()
        if not (work / "scored").exists():
            score_into(folder, self.benchmark, name, self.workers, self.scorer)
            (work / "scored").touch()
        if not self.publish:
            log(f"== {name}: checked, not uploaded: the scores are in {self.metrics / 'models' / name}")
            return
        if not (work / "scores-uploaded").exists():
            publish.upload_metrics(name, self.metrics)
            (work / "scores-uploaded").touch()
        if not (work / "predictions-uploaded").exists():
            self.api.upload_folder(
                repo_id=publish.PREDICTIONS_REPO,
                repo_type="dataset",
                folder_path=str(folder),
                path_in_repo=f"predictions/{name}",
                commit_message=f"{name}: strided predictions on {self.revision}",
            )
            (work / "predictions-uploaded").touch()
        self.add_to_manifest(source, model, trained)
        shutil.rmtree(work)
        work.mkdir()
        (work / "done").touch()
        log(f"== {name}: shipped")

    def settings_kept(self, name: str) -> dict[str, float]:
        return json.loads((self.out / f"{name}.settings.json").read_text())["thresholds"]

    def add_to_manifest(self, source: Source, model: PredictionModel, trained: DatasetEntry) -> None:
        """Add the set to the manifest of the predictions repo. Two queues (this machine and a pod) can add at once: the commit is made on the head that was read, and when the hub's head moved
        meanwhile the entry is added to the new manifest instead."""
        key = (
            trained["revision"] if trained["repo"] == DATASET_REPO else trained["repo"].split("/")[-1]
        )  # a version of ours is named by its tag
        manifest = self.out / "manifest.json"
        for _ in range(MANIFEST_TRIES):
            head = self.api.repo_info(publish.PREDICTIONS_REPO, repo_type="dataset").sha
            manifest.write_text(Path(hf_hub_download(publish.PREDICTIONS_REPO, "manifest.json", head, "dataset")).read_text())
            content: Manifest = json.loads(manifest.read_text())
            content["datasets"].setdefault(key, trained)
            manifest.write_text(json.dumps(content, indent=2) + "\n")
            add_prediction(
                manifest,
                dataset_key=self.revision,
                dataset=self.entry,
                model_id=source.name,
                model=model,
                trained_on=key,
                prediction_id=source.name,
                label=source.name,
            )
            try:
                self.api.upload_file(
                    path_or_fileobj=str(manifest),
                    path_in_repo="manifest.json",
                    repo_id=publish.PREDICTIONS_REPO,
                    repo_type="dataset",
                    commit_message=f"manifest: add {source.name}",
                    parent_commit=head,
                )
                return
            except HfHubHTTPError as error:
                if error.response.status_code not in (409, 412):
                    raise
                log("the manifest moved while it was being changed: adding to the new one")
        raise RuntimeError(f"the manifest of {publish.PREDICTIONS_REPO} kept moving: {MANIFEST_TRIES} tries")


def ship_models(
    names: list[str],
    available: dict[str, Source],
    dataset: str,
    metrics: Path,
    out: Path,
    workers: int,
    device: str | None,
    scorer: str,
    publish_to_hub: bool = True,
) -> list[str]:
    """Ship the models in `names` one after the other; the ones that failed (the others go on). A model that is in the manifest is skipped."""
    shipper = Shipper(dataset, metrics, out, workers, device, scorer, publish_to_hub)
    done, failed = (
        (shipped_names() if publish_to_hub else set[str]()),
        list[str](),
    )  # a check run does not look at what is shipped, it shipped nothing
    for name in names:
        if name in done:
            log(f"== {name}: in the manifest already")
            continue
        try:
            shipper.ship(available[name])
        except Exception:  # noqa: BLE001  # one model failing must not stop the others; it is reported and tried again by the next run
            traceback.print_exc()
            failed.append(name)
    log(f"done; failed: {', '.join(failed) or 'none'}")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="hub:<repo>@<revision>: the dataset version to predict")
    parser.add_argument("--metrics", type=Path, required=True, help="a clone of the metrics repo, with the benchmark of the version")
    parser.add_argument("--models", help="comma separated; default: every model of the model repo that can be run")
    parser.add_argument("--out", type=Path, default=Path("outputs/ship"), help="where the models are worked on (default outputs/ship)")
    parser.add_argument("--workers", type=int, default=8, help="processes making polygons and scoring")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the best there is)")
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the models that can be run, in the order they are shipped, and stop: to run each in a process of its own (memory)",
    )
    args = parser.parse_args()
    api = HfApi()
    available = catalogue(api)
    if args.list:
        print("\n".join(available))
        return
    names = args.models.split(",") if args.models else list(available)
    if unknown := [n for n in names if n not in available]:
        sys.exit(f"no model {unknown} in {publish.MODEL_REPO} that can be run: {', '.join(available)}")
    failed = ship_models(
        names, available, args.dataset, args.metrics, args.out, args.workers, args.device, scorer_commit(Path(__file__).resolve())
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
