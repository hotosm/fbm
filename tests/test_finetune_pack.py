"""Packing the runs of a fine-tune variant as a change of the fine-tuning benchmark."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from finetune import pack
from predictions.score import Json

MODEL = "v1.1"
POOL = {"pool_polygons": 200, "seed": 1, "tiles": [[0, 0, 5]]}


def _run(root: Path, run: str, pq_value: float) -> None:
    (root / "results").mkdir(parents=True, exist_ok=True)
    result = {
        "scorer": "abc",
        "scored_at": "2026-11-21",
        "slices": {"all": {"pq": {"value": pq_value}}},
        "finetune": {"model": MODEL, "dataset": "d", "recipe": {"lr": 1}},
    }
    (root / "results" / f"{run}.json").write_text(json.dumps(result))
    scores = root / "models" / run / "tile_scores"
    scores.mkdir(parents=True)
    pq.write_table(pa.table({"project_id": ["49804", "49804"], "tp": [1, 2]}), scores / "49804.parquet")


def _project(root: Path) -> None:
    (root / "projects" / "49804").mkdir(parents=True)
    (root / "projects" / "49804" / "pool.json").write_text(json.dumps(POOL))


def _root(tmp_path: Path, extra: dict[str, float] | None = None) -> Path:
    root = tmp_path / "runs"
    _project(root)
    for run, value in {f"{MODEL}-p0": 0.49, f"{MODEL}-p100-matched400": 0.495, f"{MODEL}-p200-matched400": 0.5, **(extra or {})}.items():
        _run(root, run, value)
    return root


def test_runs_read_the_run_names(tmp_path: Path) -> None:
    root = _root(tmp_path, {f"{MODEL}-p0-wspool100": 0.49, f"{MODEL}-p100-matched400-wspool": 0.5})
    found = {r.id: (r.n, r.finetuned, r.source, r.again) for r in pack.runs([root], MODEL)}
    assert found[f"{MODEL}-p0"] == (0, False, None, None)
    assert found[f"{MODEL}-p200-matched400"] == (200, True, None, None)
    assert found[f"{MODEL}-p0-wspool100"] == (0, False, "pool", 100)
    assert found[f"{MODEL}-p100-matched400-wspool"] == (100, True, "pool", None)


def test_best_pq_is_the_best_fine_tune_with_the_published_settings(tmp_path: Path) -> None:
    root = _root(tmp_path, {f"{MODEL}-p200-matched400-wspool": 0.9})
    assert pack.best_pq(root, MODEL) == 0.5


def test_pack_writes_the_change(tmp_path: Path) -> None:
    folder = pack.pack([_root(tmp_path)], MODEL, "x", "d", tmp_path / "out")
    assert sorted(p.name for p in folder.iterdir()) == ["change.json", "results.json", "tile_scores.parquet"]
    assert json.loads((folder / "change.json").read_text())["polygons"] == [100, 200]
    assert set(json.loads((folder / "results.json").read_text())["published"]) == {"0", "100", "200"}
    assert (tmp_path / "out" / "finetuning" / MODEL / "benchmark.json").exists()


def test_pack_leaves_out_a_retune_without_its_n_0(tmp_path: Path) -> None:
    root = _root(tmp_path, {f"{MODEL}-p100-matched400-wspool": 0.5})
    folder = pack.pack([root], MODEL, "x", "d", tmp_path / "out")
    assert json.loads((folder / "change.json").read_text())["settings"] == ["published"]


def test_pack_keeps_a_retune_with_its_n_0(tmp_path: Path) -> None:
    root = _root(tmp_path, {f"{MODEL}-p100-matched400-wspool": 0.5, f"{MODEL}-p0-wspool100": 0.49})
    folder = pack.pack([root], MODEL, "x", "d", tmp_path / "out")
    assert json.loads((folder / "change.json").read_text())["settings"] == ["published", "pool"]


def test_pack_refuses_an_existing_change(tmp_path: Path) -> None:
    root = _root(tmp_path)
    pack.pack([root], MODEL, "x", "d", tmp_path / "out")
    with pytest.raises(SystemExit):
        pack.pack([root], MODEL, "x", "d", tmp_path / "out")


def test_pack_refuses_another_split_than_the_hub(tmp_path: Path) -> None:
    root = _root(tmp_path)
    other: dict[str, Json] = {"model": MODEL, "pool_polygons": 450, "seed": 1, "projects": {}}
    with pytest.raises(SystemExit):
        pack.pack([root], MODEL, "x", "d", tmp_path / "out", other)
