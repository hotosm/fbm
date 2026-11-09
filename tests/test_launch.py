from pathlib import Path

import pytest

from training import launch, speed
from training.launch import RESUME_FILES, machine_args, restore_files, stages
from training.preflight import dataset_id


def test_the_stages_are_the_training_first_and_then_the_ones_that_may_fail() -> None:
    found = stages(["ds"], "m", "abc")
    assert [s.name for s in found] == ["train", "sweep", "predict", "score", "upload"]
    assert [s.required for s in found] == [True, False, False, False, False]
    assert found[3].env["HOT_MODEL"] == "m" and found[3].env["HOT_SCORER"] == "abc"


def test_a_dataset_link_becomes_its_id() -> None:
    assert dataset_id("https://huggingface.co/datasets/a/b") == "a/b"
    assert dataset_id("a/b") == "a/b"


def test_the_machine_args_leave_what_the_caller_chose_alone() -> None:
    assert "--device" not in machine_args(["--device", "cpu"], 8, None, "x", {})
    assert machine_args(["--procs", "3", "--min-sps", "1"], 8, None, "x", {}) == ["--device", "cuda"]
    found = machine_args([], 8, 4, "unknown gpu", {})
    assert found[:4] == ["--device", "cuda", "--procs", "2"]  # 4 vCPUs the provider gives, minus 2


def test_restore_continues_from_this_run_else_the_earlier_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch, "OUTPUTS", tmp_path)
    for run in ("a", "b"):
        (tmp_path / run / "out").mkdir(parents=True)
    assert restore_files(tmp_path / "a", None) == []
    (tmp_path / "b" / "out" / "resume.pt").write_text("x")
    (tmp_path / "b" / "out" / "perf.jsonl").write_text("x")
    assert [f.name for f in restore_files(tmp_path / "a", "b")] == ["resume.pt", "perf.jsonl"]
    (tmp_path / "a" / "out" / "resume.pt").write_text("y")
    assert [f.parent.parent.name for f in restore_files(tmp_path / "a", "b")] == ["a"]
    assert "resume.pt" in RESUME_FILES


def test_the_expected_speed_is_the_median_of_earlier_runs_else_the_table_for_the_healthy_recipe(tmp_path: Path) -> None:
    assert speed.expected_sps("NVIDIA GeForce RTX 4090", {}, tmp_path) is None  # not the recipe the table was measured with
    assert (
        speed.expected_sps(
            "NVIDIA GeForce RTX 4090",
            {"encoder": "vits16", "decoder_hidden": 128, "decoder_fine": 1, "img_size": 512, "batch_size": 32},
            tmp_path,
        )
        == 229
    )


def test_a_run_is_refused_before_it_is_billed_when_the_baseline_has_no_scores_on_the_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    from training import preflight

    def missing(url: str, token: str | None, method: str = "GET") -> tuple[int, bytes]:
        raise urllib.error.HTTPError(url, 404, "not found", None, None)  # pyright: ignore[reportArgumentType]  # the headers are not read

    lines: list[str] = []
    monkeypatch.setattr(preflight, "hf_get", missing)
    with pytest.raises(SystemExit, match="ship it on v9.9 first"):
        preflight.check_baseline("token", "v9.9", lines.append)

    def found(url: str, token: str | None, method: str = "GET") -> tuple[int, bytes]:
        return 200, b""

    monkeypatch.setattr(preflight, "hf_get", found)
    preflight.check_baseline("token", "v1.1", lines.append)
    assert lines == ["HF: the baseline v1.0-a has scores on v1.1"]
