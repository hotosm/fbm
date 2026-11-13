import json
from pathlib import Path

import pytest

from training.publish import (
    Json,
    Launch,
    bill,
    build,
    metrics_files,
    postprocess,
    problems,
    read,
    table,
    unwritable,
    with_prediction,
    with_table,
)

LAUNCH = Launch(
    name="v9.9-test",
    description="A test model.",
    code_commit="abc1234",
    dataset_commit="def5678",
    context_commit=None,
    gpu="NVIDIA GeForce RTX 4090",
    price_usd_per_h=0.34,
    billed_s=3600,
    cost_usd=0.34,
    vcpus=16,
)
METRICS: dict[str, Json] = {
    "panoptic_tuned_weighted": {"thresholds": {"footprint_interior": 0.5, "flow_steps": 40, "min_instance_area": 30}}
}
CONFIG: dict[str, Json] = {
    "run_id": "trn-1",
    "img_size": 256,
    "revision": "v1.0",
    "epochs": 15,
    "work": "work",
    "out": "out",
    "procs": 8,
    "min_sps": 0,
}


def made_run(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    (out / "dinov3_decoder_best.pt").write_bytes(b"weights")
    (out / "loss_history.json").write_text("{}")
    steps = [
        {"kind": "train", "samples_per_s": s, "data_wait_frac": w, "gpu_util": g}
        for s, w, g in ((100.0, 0.1, 90.0), (200.0, 0.3, 95.0), (300.0, 0.2, 99.0))
    ]
    epochs = [
        {"kind": "epoch", "train_s": 400.0, "val_s": 40.0, "pq_s": 10.0},
        {"kind": "epoch", "train_s": 500.0, "val_s": 50.0, "pq_s": 0.0},
    ]
    (out / "perf.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [*steps, *epochs]))
    (out / "system.json").write_text(json.dumps({"torch": "2.11.0", "ram_gb": 125, "gpu": "x", "gpu_mem_gb": 23.5, "cuda": "12.8"}))
    (out / "metrics.json").write_text(json.dumps(METRICS))
    (out / "config.json").write_text(json.dumps(CONFIG))
    return out


def test_a_built_folder_passes_its_own_check(tmp_path: Path) -> None:
    folder = tmp_path / "v9.9-test"
    build(made_run(tmp_path), folder, LAUNCH)
    assert problems(folder) == []
    assert (folder / "decoder.pt").read_bytes() == b"weights"
    assert read(folder / "model.json")["trained_on_splits"] == ["train"]


def test_the_run_keeps_the_hardware_and_the_speed_it_trained_at(tmp_path: Path) -> None:
    folder = tmp_path / "v9.9-test"
    build(made_run(tmp_path), folder, LAUNCH)
    run = read(folder / "run.json")
    assert run["hardware"] == {"gpu_mem_gb": 23.5, "cuda": "12.8", "torch": "2.11.0", "ram_gb": 125, "vcpus_allocated": 16}
    assert run["throughput"] == {
        "median_train_samples_per_s": 200.0,
        "median_data_wait_frac": 0.2,
        "median_gpu_util": 95.0,
        "epoch_wall_s_median": 500.0,
    }


def test_the_encoder_of_a_run_that_trained_it_goes_into_the_folder_and_a_run_without_one_has_none(tmp_path: Path) -> None:
    out = made_run(tmp_path)
    build(out, tmp_path / "v9.9-plain", LAUNCH)
    assert not (tmp_path / "v9.9-plain" / "encoder.pt").exists()
    (out / "dinov3_encoder_best.pt").write_bytes(b"convnext")
    build(out, tmp_path / "v9.9-tuned", LAUNCH)
    assert (tmp_path / "v9.9-tuned" / "encoder.pt").read_bytes() == b"convnext"


def test_the_config_loses_the_settings_of_the_machine(tmp_path: Path) -> None:
    folder = tmp_path / "v9.9-test"
    build(made_run(tmp_path), folder, LAUNCH)
    assert read(folder / "config.json") == {"run_id": "trn-1", "img_size": 256, "revision": "v1.0", "epochs": 15}


def test_the_postprocess_names_the_tuned_settings_as_the_other_models_do() -> None:
    assert postprocess(METRICS, 256) == {
        "format": 1,
        "third_output": "interior-vector",
        "grid_px": 256,
        "settings_used": {"FOOTPRINT_INTERIOR": 0.5, "FLOW_STEPS": 40, "MIN_INSTANCE_AREA": 30},
    }


def test_the_settings_of_the_strided_sweep_come_before_those_of_single_tiles() -> None:
    metrics: dict[str, Json] = {**METRICS, "panoptic_tuned_strided": {"thresholds": {"footprint_interior": 0.78, "flow_steps": 52}}}
    assert postprocess(metrics, 256)["settings_used"] == {"FOOTPRINT_INTERIOR": 0.78, "FLOW_STEPS": 52}


def test_a_run_without_a_sweep_has_no_postprocess() -> None:
    with pytest.raises(ValueError, match="sweep"):
        postprocess({"panoptic": {}}, 256)


def test_a_folder_with_a_file_missing_or_a_wrong_name_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "other-name"
    build(made_run(tmp_path), folder, LAUNCH)
    assert any("names the model" in p for p in problems(folder))
    (folder / "perf.jsonl").unlink()
    assert problems(folder) == ["perf.jsonl is missing"]


def test_an_unknown_commit_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "v9.9-test"
    build(made_run(tmp_path), folder, LAUNCH)
    run = read(folder / "run.json")
    run["code_commit"] = None
    (folder / "run.json").write_text(json.dumps(run))
    assert problems(folder) == ["run.json: code_commit is empty"]


def test_the_pods_are_billed_from_their_creation_to_the_event_that_ended_them() -> None:
    events: list[dict[str, Json]] = [
        {"event": "pod_created", "t": 2.0, "cost_per_hr": 0.22},
        {"event": "ssh_ready", "t": 40.0, "gpu": "NVIDIA GeForce RTX 3090, 24576 MiB, 570"},
        {"event": "pod_lost", "t": 3602.0},
        {"event": "pod_created", "t": 3610.0, "cost_per_hr": 0.34},
        {"event": "ssh_ready", "t": 3650.0, "gpu": "NVIDIA GeForce RTX 4090, 24564 MiB, 570"},
        {"event": "torn_down", "t": 7210.0},
    ]
    seconds, cost, price, gpu = bill(events)
    assert (seconds, price, gpu) == (7200, 0.34, "NVIDIA GeForce RTX 4090")
    assert cost == round(3600 / 3600 * 0.22 + 3600 / 3600 * 0.34, 2)


def test_a_pod_that_was_never_ended_is_an_error() -> None:
    with pytest.raises(ValueError, match="never ended"):
        bill([{"event": "pod_created", "t": 1.0, "cost_per_hr": 0.2}])


def test_the_readme_table_lists_ours_first_and_replaces_the_old_one() -> None:
    models: dict[str, dict[str, Json]] = {
        "b-ref": {"name": "b-ref", "category": "Reference", "released": "2025-01-01", "description": "elsewhere"},
        "a-ours": {"name": "a-ours", "category": "Lund AI Society", "released": "2026-11-01", "description": "ours"},
    }
    rows = table(models).splitlines()
    assert rows[2].startswith("| [a-ours]") and rows[3].startswith("| [b-ref]")
    readme = "intro\n\n" + table({"old": models["a-ours"]}) + "\n\nAlso in this repo"
    updated = with_table(readme, models)
    assert "[old]" not in updated and updated.startswith("intro\n\n") and updated.endswith("\n\nAlso in this repo")


DATASET: dict[str, Json] = {"repo": "x/y", "revision": "v1.1", "label": "v1.1", "tiles": 7, "commit": "c"}


def test_a_prediction_set_is_added_to_the_manifest_with_the_dataset_and_the_model_commit() -> None:
    first = with_prediction(
        {"format": 1, "datasets": {}, "models": {}, "predictions": {}}, "v9.9-test", ["mask", "boundary"], DATASET, "abc"
    )
    assert first["datasets"] == {"v1.1": DATASET} and first["models"] == {
        "v9.9-test": {"repo": "LundAISociety/hot-models", "revision": "abc", "trained_on": "v1.1"}
    }
    assert first["predictions"] == {
        "v9.9-test": {
            "label": "v9.9-test",
            "model": "v9.9-test",
            "dataset": "v1.1",
            "channels": ["mask", "boundary"],
            "file": "predictions/v9.9-test/channels.parquet",
            "polygons": "predictions/v9.9-test/polygons.parquet",
        }
    }
    second = with_prediction(first, "other", ["mask"], DATASET, "def")
    assert isinstance(second["predictions"], dict) and set(second["predictions"]) == {"v9.9-test", "other"}
    with pytest.raises(SystemExit, match="already"):
        with_prediction(second, "other", ["mask"], DATASET, "ghi")


def test_the_scores_of_a_run_go_to_the_metrics_repo_without_touching_what_it_has(tmp_path: Path) -> None:
    for path in (
        "schema.json",
        "benchmarks/v1.1/tiles.parquet",
        "benchmarks/v1.1/benchmark.json",
        "models/m/results/v1.1.json",
        "models/m/tile_scores/v1.1.parquet",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("x")
    assert set(metrics_files(tmp_path, [], "m")) == {
        "schema.json",
        "benchmarks/v1.1/tiles.parquet",
        "benchmarks/v1.1/benchmark.json",
        "models/m/results/v1.1.json",
        "models/m/tile_scores/v1.1.parquet",
    }
    have = ["schema.json", "benchmarks/v1.1/tiles.parquet", "benchmarks/v1.1/benchmark.json", "models/other/results/v1.1.json"]
    assert set(metrics_files(tmp_path, have, "m")) == {
        "models/m/results/v1.1.json",
        "models/m/tile_scores/v1.1.parquet",
    }  # the schema and the benchmark are there
    with pytest.raises(SystemExit, match="not overwritten"):
        metrics_files(tmp_path, [*have, "models/m/results/v1.1.json"], "m")


def who(role: str, scoped: list[Json] | None = None) -> dict[str, Json]:
    token: dict[str, Json] = {"role": role}
    if scoped is not None:
        token["fineGrained"] = {"scoped": scoped}
    return {"name": "me", "auth": {"accessToken": token}}


def test_a_token_that_may_not_write_to_the_repos_of_a_run_is_found_before_the_run() -> None:
    assert unwritable(who("write")) == []
    assert len(unwritable(who("read"))) == 3
    org: list[Json] = [{"entity": {"type": "org", "name": "LundAISociety"}, "permissions": ["repo.content.read", "repo.write"]}]
    assert unwritable(who("fineGrained", org)) == []
    read_only: list[Json] = [{"entity": {"type": "org", "name": "LundAISociety"}, "permissions": ["repo.content.read"]}]
    assert len(unwritable(who("fineGrained", read_only))) == 3
    one: list[Json] = [{"entity": {"type": "model", "name": "LundAISociety/hot-models"}, "permissions": ["repo.write"]}]
    assert unwritable(who("fineGrained", one)) == ["dataset LundAISociety/hot-building-predictions", "dataset LundAISociety/hot-metrics"]
    assert len(unwritable({"name": "me"})) == 3  # no token information: nothing is assumed


def test_a_schema_that_is_not_the_scorers_is_refused(tmp_path: Path) -> None:
    from predictions.format import SCHEMA_FILE, check_schema

    same = tmp_path / "same.json"
    same.write_text(SCHEMA_FILE.read_text())
    check_schema(same)  # the same content, whatever the layout of the file
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"format": 1, "counts": {}, "metrics": []}))
    with pytest.raises(SystemExit, match="differs"):
        check_schema(other)
