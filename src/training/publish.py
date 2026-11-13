"""A trained model as a folder of the model repo, built from a run and uploaded to the hub.

The folder is what the repo's standard asks of every new model (LundAISociety/hot-models/<name>/):

decoder.pt          the weights of the epoch with the highest validation panoptic quality (a bare state dict)
encoder.pt          when the run trained the ConvNeXt (`finetuned_encoder` in config.json): its weights of that epoch, which the decoder needs (a bare state dict, fp32)
config.json         the run's config.json without the settings of the machine it ran on
loss_history.json,  perf.jsonl, metrics.json: written by the worker
postprocess.json    the tuned watershed settings of metrics.json
run.json            what the run was and cost: the commits it ran on, the pods, the price
model.json          what the model is called and is: name, description, release date, category, the splits it trained on, inference timing

`train-model` builds and uploads the folder when a run has finished; `upload-model <folder>` uploads one that was built before. Nothing is overwritten.
"""

import argparse
import json
import shutil
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from predictions.format import METRICS_REPO
from training.hot_worker import recipe

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]

MODEL_REPO = "LundAISociety/hot-models"
PREDICTIONS_REPO = "LundAISociety/hot-building-predictions"  # where the pod puts the strided predictions of a model (upload_worker.py), under predictions/<name>/
TREE = f"https://huggingface.co/{MODEL_REPO}/tree/main"
TABLE_HEADER = "| model | category | released | what it is |"
CATEGORY = "Lund AI Society"
REFERENCE = "Reference"  # the category of a model trained elsewhere, scored for comparison
THIRD_OUTPUT = "interior-vector"  # the kind of watershed (watersheds.kind_of): the interior and the vector, no perimeter map, every model of this recipe; "vector" before v1.1-b
MACHINE_SETTINGS = (
    "work",
    "out",
    "device",
    "procs",
    "resume",
    "min_sps",
    "max_minutes",
)  # of config.json: where and how long it ran, not what it trained
FILES = ("decoder.pt", "config.json", "loss_history.json", "perf.jsonl", "metrics.json", "postprocess.json", "run.json", "model.json")
RUN_KEYS = ("run_id", "code_commit", "dataset_commit", "context_commit", "provider", "gpu", "price_usd_per_h", "billed_s", "cost_usd")
MODEL_KEYS = ("name", "description", "released", "category", "trained_on_splits", "inference")
FORMAT = 1
STRIDED_SETTINGS = (
    "panoptic_tuned_strided"  # the keys of metrics.json that hold the watershed settings (sweep_worker.py, trainer.tune_best)
)
TILE_SETTINGS = "panoptic_tuned_weighted"


@dataclass(frozen=True)
class Launch:
    """What the launcher knows about a run and the worker does not."""

    name: str
    description: str
    code_commit: str
    dataset_commit: str
    context_commit: str | None
    gpu: str
    price_usd_per_h: float
    billed_s: int
    cost_usd: float
    vcpus: int  # of the pod


def read(path: Path) -> dict[str, Json]:
    data: Json = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path} is not a json object")
    return data


def write(path: Path, data: Mapping[str, Json]) -> None:
    path.write_text(json.dumps(data, indent=1) + "\n")


def number(value: Json) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{value!r} is not a number")
    return float(value)


def bill(events: Sequence[Mapping[str, Json]]) -> tuple[int, float, float, str]:
    """The seconds the pods were up, what they cost, the price per hour and the GPU of the last pod.

    A pod is billed from its `pod_created` event to the one that ended it: `pod_lost`, `pod_slow`, or `torn_down` for the last."""
    seconds, cost, started, price, gpu = 0.0, 0.0, None, 0.0, ""
    for event in events:
        what, at = event["event"], number(event["t"])
        if what == "pod_created":
            started, price = at, number(event["cost_per_hr"])
        elif what == "ssh_ready":
            line = event["gpu"]
            gpu = line.split(",")[0] if isinstance(line, str) else gpu
        elif what in ("pod_lost", "pod_slow", "torn_down") and started is not None:
            seconds += at - started
            cost += (at - started) / 3600 * price
            started = None
    if started is not None:
        raise ValueError("a pod was created and never ended")
    return round(seconds), round(cost, 2), price, gpu


def throughput(perf: Path) -> dict[str, Json]:
    """How fast the training ran, from its `perf.jsonl`: the median samples/s, share of time the main process waited for the data loader, GPU use and seconds per epoch; what the file has no rows for is left out."""
    rows = [json.loads(line) for line in perf.read_text().splitlines() if line.strip()]
    steps = [r for r in rows if r.get("kind") == "train"]
    epochs = [r for r in rows if r.get("kind") == "epoch" and {"train_s", "val_s", "pq_s"} <= r.keys()]

    def median(values: list[float]) -> float:
        return round(statistics.median(values), 3)

    found: dict[str, Json] = {}
    if steps:
        found["median_train_samples_per_s"] = median([r["samples_per_s"] for r in steps])
        found["median_data_wait_frac"] = median([r["data_wait_frac"] for r in steps])
    if any("gpu_util" in r for r in steps):
        found["median_gpu_util"] = median([r["gpu_util"] for r in steps if "gpu_util" in r])
    if epochs:
        found["epoch_wall_s_median"] = median([r["train_s"] + r["val_s"] + r["pq_s"] for r in epochs])
    return found


def hardware(system: Path, vcpus: int) -> dict[str, Json]:
    """The machine of a run, from its `system.json` and the vCPUs the pod was given."""
    info = read(system)
    return {
        "gpu_mem_gb": info.get("gpu_mem_gb"),
        "cuda": info.get("cuda"),
        "torch": info.get("torch"),
        "ram_gb": info.get("ram_gb"),
        "vcpus_allocated": vcpus,
    }


def postprocess(metrics: Mapping[str, Json], img_size: int) -> dict[str, Json]:
    """The settings the predictions were made with, named as the other models' postprocess.json does: those the strided sweep chose (predict_worker.py uses
    them), or those of the sweep over single tiles when the strided one did not run."""
    tuned = metrics.get(STRIDED_SETTINGS) or metrics.get(TILE_SETTINGS)
    if tuned is None:
        raise ValueError("metrics.json has no tuned settings: the sweep did not run")
    if not isinstance(tuned, dict) or not isinstance(tuned["thresholds"], dict):
        raise TypeError("metrics.json: the tuned settings have no thresholds")
    return {
        "format": FORMAT,
        "third_output": THIRD_OUTPUT,
        "grid_px": img_size,
        "settings_used": {k.upper(): v for k, v in tuned["thresholds"].items()},
    }


def build(out: Path, folder: Path, launch: Launch) -> None:
    """Make `folder` from the worker's `out`; the folder's name is the model's."""
    folder.mkdir(parents=True)
    shutil.copy(out / "dinov3_decoder_best.pt", folder / "decoder.pt")
    if (out / "dinov3_encoder_best.pt").exists():
        shutil.copy(out / "dinov3_encoder_best.pt", folder / "encoder.pt")
    for name in ("loss_history.json", "perf.jsonl", "metrics.json"):
        shutil.copy(out / name, folder / name)
    config = read(out / "config.json")
    write(folder / "config.json", {k: v for k, v in config.items() if k not in MACHINE_SETTINGS})
    write(folder / "postprocess.json", postprocess(read(out / "metrics.json"), int(number(config["img_size"]))))
    machine, speed = hardware(out / "system.json", launch.vcpus), throughput(out / "perf.jsonl")
    write(folder / "run.json", {
        "format": FORMAT, "run_id": config["run_id"], "code_commit": launch.code_commit, "dataset_commit": launch.dataset_commit,
        "context_commit": launch.context_commit, "provider": "RunPod", "gpu": launch.gpu, "price_usd_per_h": launch.price_usd_per_h,
        "billed_s": launch.billed_s, "cost_usd": launch.cost_usd,
        "hardware": machine, "throughput": speed,
    })  # fmt: skip
    write(folder / "model.json", {
        "format": FORMAT, "name": launch.name, "description": launch.description, "released": date.today().isoformat(), "category": CATEGORY,
        "trained_on_splits": [recipe.TRAIN_SPLIT], "inference": None,
    })  # fmt: skip


def problems(folder: Path) -> list[str]:
    """What is wrong with a model folder, as sentences; empty when it can be uploaded."""
    found = [f"{name} is missing" for name in FILES if not (folder / name).is_file()]
    if found:
        return found
    for name, keys in (("run.json", RUN_KEYS), ("model.json", MODEL_KEYS)):
        data = read(folder / name)
        found += [f"{name} has no {key}" for key in keys if key not in data]
        found += [
            f"{name}: {key} is empty"
            for key in keys
            if key in data and data[key] in (None, "") and key not in ("context_commit", "inference")
        ]
    found += [f"config.json still has {key}, a setting of the machine" for key in MACHINE_SETTINGS if key in read(folder / "config.json")]
    settings = read(folder / "postprocess.json").get("settings_used")
    if not isinstance(settings, dict) or not settings:
        found.append("postprocess.json has no settings_used")
    if read(folder / "model.json").get("name") != folder.name:
        found.append(f"model.json names the model {read(folder / 'model.json').get('name')!r}, the folder is {folder.name!r}")
    return found


def with_prediction(
    manifest: Mapping[str, Json], name: str, channels: Sequence[str], dataset: Mapping[str, Json], model_commit: str
) -> dict[str, Json]:
    """The predictions repo's manifest with the strided prediction set of model `name` added (the set is `predictions/<name>/`, made on `dataset` by the model at `model_commit` of the model repo, trained on
    the same dataset version). An id the manifest has is never changed."""

    def section(key: str) -> dict[str, Json]:
        value = manifest.get(key)
        return dict(value) if isinstance(value, dict) else {}

    datasets, models, predictions = section("datasets"), section("models"), section("predictions")
    if name in predictions or name in models:
        raise SystemExit(f"the predictions manifest has {name} already: published ids are not changed")
    revision = str(dataset["revision"])
    datasets.setdefault(revision, dict(dataset))
    models[name] = {"repo": MODEL_REPO, "revision": model_commit, "trained_on": revision}
    predictions[name] = {
        "label": name,
        "model": name,
        "dataset": revision,
        "channels": list(channels),
        "file": f"predictions/{name}/channels.parquet",
        "polygons": f"predictions/{name}/polygons.parquet",
    }
    return {**manifest, "format": manifest.get("format", 1), "datasets": datasets, "models": models, "predictions": predictions}


def add_prediction_entry(name: str, prediction: Path) -> None:
    """Add the strided predictions that the pod uploaded (`prediction.json` of the run) to the manifest of the predictions repo, naming the model repo's current commit, which has the model."""
    from huggingface_hub import HfApi

    from predictions.models._common import hf_hub_download

    info = read(prediction)
    channels, dataset = info["channels"], info["dataset"]
    if not isinstance(channels, list) or not isinstance(dataset, dict):
        raise TypeError(f"{prediction} is not what upload_worker.py writes")
    api = HfApi()
    manifest = read(Path(hf_hub_download(PREDICTIONS_REPO, "manifest.json", None, "dataset")))
    commit = api.model_info(MODEL_REPO).sha
    if commit is None:
        raise SystemExit(f"{MODEL_REPO} has no commit")
    updated = with_prediction(manifest, name, [str(c) for c in channels], dataset, commit)
    api.upload_file(
        path_or_fileobj=(json.dumps(updated, indent=2) + "\n").encode(),
        path_in_repo="manifest.json",
        repo_id=PREDICTIONS_REPO,
        repo_type="dataset",
        commit_message=f"manifest: add {name}",
    )


WRITES = (("model", MODEL_REPO), ("dataset", PREDICTIONS_REPO), ("dataset", METRICS_REPO))  # what a run writes to: (type of repo, repo)


def at(value: Json, *path: str) -> Json:
    """`value[path[0]][path[1]]...`, None where a step is not there."""
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def unwritable(who: Mapping[str, Json], repos: Sequence[tuple[str, str]] = WRITES) -> list[str]:
    """The repos (type, id) that the token behind `who` (the hub's whoami) may not write to. A token of role `write` may write everywhere it can read; a fine-grained one needs `repo.write` on the
    organisation of the repo, or on the repo itself."""
    role = at(dict(who), "auth", "accessToken", "role")
    if role in ("write", "admin"):
        return []
    scoped = at(dict(who), "auth", "accessToken", "fineGrained", "scoped") if role == "fineGrained" else None
    allowed: set[tuple[str, str]] = set()
    for entry in scoped if isinstance(scoped, list) else []:
        permissions = at(entry, "permissions")
        if isinstance(permissions, list) and "repo.write" in permissions:
            allowed.add((str(at(entry, "entity", "type")), str(at(entry, "entity", "name"))))
    return [
        f"{kind} {repo}" for kind, repo in repos if not {(kind, repo), ("org", repo.split("/")[0]), ("user", repo.split("/")[0])} & allowed
    ]


def check_write_access(token: str) -> None:
    """Stop before anything is billed when the token is bad, may not write to the repos a run writes to, or when one of them is not there."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=token)
    try:
        who: dict[str, Json] = api.whoami(token=token)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the hub's answer is a bare dict
    except HfHubHTTPError as error:
        raise SystemExit(f"the HF token is rejected by the hub: {error}") from error
    if no := unwritable(who):
        raise SystemExit(f"the HF token ({who.get('name')}) may not write to: {', '.join(no)}")
    for kind, repo in WRITES:
        try:
            api.repo_info(repo, repo_type=kind)
        except HfHubHTTPError as error:
            raise SystemExit(f"{repo} ({kind}) is not reachable with this token: {error}") from error


def metrics_files(folder: Path, existing: Sequence[str], name: str) -> dict[str, Path]:
    """The files of a run's scores (`folder` has schema.json, benchmarks/<version>/ and models/<name>/, as score_worker.py makes them) that the metrics repo should get, by their path in it: the run's own
    `models/<name>/`, and the schema and the benchmark only when the repo does not have them (a benchmark is never changed). A model the repo has is refused: nothing is overwritten."""
    if any(path.startswith(f"models/{name}/") for path in existing):
        raise SystemExit(f"{METRICS_REPO} has scores of {name} already: not overwritten")
    files = {f.relative_to(folder).as_posix(): f for f in sorted(folder.rglob("*")) if f.is_file()}
    have_benchmarks = {"/".join(path.split("/")[:2]) for path in existing if path.startswith("benchmarks/")}
    return {
        path: f
        for path, f in files.items()
        if path.startswith(f"models/{name}/")
        or (path == "schema.json" and path not in existing)
        or (path.startswith("benchmarks/") and "/".join(path.split("/")[:2]) not in have_benchmarks)
    }


def upload_metrics(name: str, folder: Path, repo: str = METRICS_REPO) -> None:
    """Add the scores of model `name` (and the benchmark, when it is new) to the metrics repo, in one commit."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    existing = api.list_repo_files(repo, repo_type="dataset")
    if "schema.json" in existing:  # the repo's registry has to be the scorer's
        from predictions.format import check_schema
        from predictions.models._common import hf_hub_download

        check_schema(Path(hf_hub_download(repo, "schema.json", None, "dataset")))
    files = metrics_files(folder, existing, name)
    api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=[CommitOperationAdd(path, str(f)) for path, f in files.items()],
        commit_message=f"{name}: scores on every tile of its dataset version",
    )
    print(f"https://huggingface.co/datasets/{repo}/tree/main/models/{name}")


def table(models: Mapping[str, Mapping[str, Json]]) -> str:
    """The README's table of models, one row per model.json: ours first, then the references."""
    rows = [
        f"| [{m['name']}]({TREE}/{folder}) | {m['category']} | {m['released']} | {m['description']} |"
        for folder, m in sorted(models.items(), key=lambda item: (item[1]["category"] == REFERENCE, item[0]))
    ]
    return "\n".join([TABLE_HEADER, "|---|---|---|---|", *rows])


def with_table(readme: str, models: Mapping[str, Mapping[str, Json]]) -> str:
    """The README with its table of models replaced."""
    if TABLE_HEADER not in readme:
        raise SystemExit(
            f"the README of {MODEL_REPO} has no table with the header {TABLE_HEADER!r}: it is not in the new layout yet (scripts/migrate_model_repo.py)"
        )
    start = readme.index(TABLE_HEADER)
    return readme[:start] + table(models) + readme[readme.index("\n\n", start) :]


def upload(folder: Path) -> None:
    """Add the folder to the model repo, on main, and the model to the README's table. Refuses a folder with problems and a name the repo already has."""
    found = problems(folder)
    if found:
        raise SystemExit("not uploaded:\n  " + "\n  ".join(found))
    from huggingface_hub import HfApi

    from predictions.models._common import (
        hf_hub_download,
    )  # here: the launcher imports this module and does not need the predictions' packages

    api = HfApi()
    if any(f.startswith(f"{folder.name}/") for f in api.list_repo_files(MODEL_REPO)):
        raise SystemExit(f"not uploaded: {MODEL_REPO} already has a model called {folder.name}")
    description = read(folder / "model.json")["description"]
    api.upload_folder(repo_id=MODEL_REPO, folder_path=folder, path_in_repo=folder.name, commit_message=f"add {folder.name}: {description}")
    models = {
        f.split("/")[0]: read(Path(hf_hub_download(MODEL_REPO, f)))
        for f in api.list_repo_files(MODEL_REPO)
        if f.count("/") == 1 and f.endswith("/model.json")
    }
    readme = with_table(Path(hf_hub_download(MODEL_REPO, "README.md")).read_text(), models)
    api.upload_file(
        path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=MODEL_REPO, commit_message=f"readme: add {folder.name}"
    )
    print(f"{TREE}/{folder.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=f"upload a model folder (built by train-model) to {MODEL_REPO}")
    parser.add_argument("folder", type=Path)
    upload(parser.parse_args(sys.argv[1:]).folder.resolve())
