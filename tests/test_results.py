import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from numpy.typing import NDArray

from pipeline.tile import tile_id
from predictions.score import (
    TILE_COUNTS,
    Benchmark,
    Json,
    load_benchmark,
    load_schema,
    metrics_of,
    results,
    scorer_commit,
    tile_counts,
)

COUNTS = {"tiles": "t", **dict.fromkeys(TILE_COUNTS, "c")}
SCHEMA = {
    "format": 1,
    "counts": COUNTS,
    "metrics": [
        {"id": "pq", "formula": "sq * rq"},
        {"id": "sq", "formula": "sum_iou / tp"},
        {"id": "rq", "formula": "tp / (tp + (fp + fn) / 2)"},
        {"id": "px_iou", "formula": "px_tp / (px_tp + px_fp + px_fn)"},
    ],
}


def write_repo(root: Path, projects: list[int], per_project: int, split: dict[int, str] | None = None) -> Benchmark:
    """A metrics repo at `root` with one benchmark `b`: `per_project` tiles for each project, in split train (even project ids) or validation."""
    (root / "schema.json").write_text(json.dumps(SCHEMA))
    folder = root / "benchmarks" / "b"
    folder.mkdir(parents=True)
    meta = {
        "format": 1,
        "id": "b",
        "name": "B",
        "description": "d",
        "dataset": {"repo": "x/y", "revision": "v1"},
        "slice_by": [{"attribute": "split", "label": "Split"}],
    }
    (folder / "benchmark.json").write_text(json.dumps(meta))
    keys = [(p, 100 + i, 7) for p in projects for i in range(per_project)]
    pq.write_table(
        pa.table(
            {
                "project_id": pa.array([k[0] for k in keys], pa.int32()),
                "tile_id": [tile_id(k[1], k[2]) for k in keys],
                "tile_x": pa.array([k[1] for k in keys], pa.int32()),
                "tile_y": pa.array([k[2] for k in keys], pa.int32()),
                "split": [(split or {}).get(k[0], "train" if k[0] % 2 == 0 else "validation") for k in keys],
            }
        ),
        folder / "tiles.parquet",
    )
    return load_benchmark(folder)


def obj(value: Json) -> dict[str, Json]:
    assert isinstance(value, dict)
    return value


def metric(out: dict[str, Json], slice_key: str, name: str) -> dict[str, Json]:
    return obj(obj(obj(out["slices"])[slice_key])[name])


def random_counts(rows: int, seed: int = 0) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    tp = rng.integers(1, 20, rows)
    return np.column_stack(
        [
            tp,
            rng.integers(0, 6, rows),
            rng.integers(0, 6, rows),
            tp * rng.uniform(0.6, 0.9, rows),
            tp * rng.uniform(0.2, 1.5, rows),
            *rng.integers(100, 5000, (3, rows)),
        ]
    ).astype(np.float64)


def make(tmp_path: Path, projects: list[int], per_project: int = 3) -> tuple[Benchmark, NDArray[np.float64]]:
    benchmark = write_repo(tmp_path, projects, per_project)
    return benchmark, random_counts(len(projects) * per_project)


def run(benchmark: Benchmark, counts: NDArray[np.float64], tmp_path: Path, baseline: NDArray[np.float64] | None = None) -> dict[str, Json]:
    return results(
        benchmark,
        load_schema(tmp_path / "schema.json"),
        counts,
        baseline,
        scorer="abc",
        scored_at="2026-11-07",
        settings={"footprint_interior": 0.5},
    )


def test_the_schema_has_to_match_the_counts_the_scorer_writes_and_use_only_what_it_defines(tmp_path: Path) -> None:
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(SCHEMA))
    assert list(load_schema(path).metrics) == ["pq", "sq", "rq", "px_iou"]
    path.write_text(json.dumps({**SCHEMA, "counts": {**COUNTS, "comp_tp": "c"}}))
    with pytest.raises(SystemExit, match="comp_tp"):
        load_schema(path)
    path.write_text(json.dumps({**SCHEMA, "metrics": [{"id": "x", "formula": "tp / nothing"}]}))
    with pytest.raises(SystemExit, match="nothing"):
        load_schema(path)
    path.write_text(json.dumps({**SCHEMA, "metrics": [{"id": "x", "formula": "y"}, {"id": "y", "formula": "x"}]}))
    with pytest.raises(SystemExit, match="depend on each other"):
        metrics_of(load_schema(path), np.ones((2, len(TILE_COUNTS))))
    path.write_text(json.dumps({**SCHEMA, "metrics": [{"id": "x", "formula": "tp ** 2"}]}))
    with pytest.raises(SystemExit, match="only use"):
        metrics_of(load_schema(path), np.ones((2, len(TILE_COUNTS))))


def test_metrics_are_formulas_over_the_counts_and_a_zero_denominator_is_undefined(tmp_path: Path) -> None:
    (tmp_path / "schema.json").write_text(json.dumps(SCHEMA))
    schema = load_schema(tmp_path / "schema.json")
    sums = np.array([[8, 2, 4, 6.0, 9.0, 60, 20, 20], [0, 1, 1, 0.0, 0.0, 0, 0, 0]])
    found = metrics_of(schema, sums)
    assert (
        found["sq"][0] == pytest.approx(0.75)
        and found["rq"][0] == pytest.approx(8 / 11)
        and found["pq"][0] == pytest.approx(0.75 * 8 / 11)
        and found["px_iou"][0] == pytest.approx(0.6)
    )
    assert np.isnan(found["sq"][1]) and np.isnan(found["pq"][1]) and found["rq"][1] == 0 and np.isnan(found["px_iou"][1])


def weighted_pq(counts: NDArray[np.float64], projects: int) -> float:
    """The weighted mean of the PQ of `projects` projects of 3 tiles each, a project counting by the square root of its labels."""
    per_project = counts.reshape(projects, 3, -1).sum(axis=1)
    tp, fp, fn, iou = per_project[:, 0], per_project[:, 1], per_project[:, 2], per_project[:, 3]
    weight = np.sqrt(tp + fn)
    return float(((iou / tp) * (tp / (tp + (fp + fn) / 2)) * weight).sum() / weight.sum())


def test_a_slice_is_the_weighted_mean_of_the_metric_of_its_projects_and_says_what_its_interval_is(tmp_path: Path) -> None:
    benchmark, counts = make(tmp_path, [2, 4, 6])
    out = run(benchmark, counts, tmp_path, baseline=random_counts(9, seed=4))
    assert metric(out, "all", "pq")["value"] == pytest.approx(weighted_pq(counts, 3), abs=1e-4)
    assert obj(obj(out["slices"])["all"])["tiles"] == 9 and obj(obj(out["slices"])["all"])["projects"] == 3
    assert out["settings"] == {"footprint_interior": 0.5} and out["scorer"] == "abc" and "benchmark" not in out and "model" not in out
    method = obj(out["method"])
    assert method["baseline"] == "v1.0-a" and "difference to the baseline" in str(method["interval"])
    assert set(metric(out, "all", "pq")) == {"value", "low", "high"}  # one number, and its interval


def test_the_baseline_has_an_interval_without_width_and_so_has_a_copy_of_it(tmp_path: Path) -> None:
    benchmark, counts = make(tmp_path, list(range(1, 11)))
    out = run(benchmark, counts, tmp_path)  # no baseline: these are the baseline's own results
    for cell in obj(out["slices"]).values():
        for name in ("pq", "sq", "rq", "px_iou"):
            m = obj(obj(cell)[name])
            assert m["low"] == m["value"] == m["high"]
    same = metric(run(benchmark, counts, tmp_path, baseline=counts * 3), "all", "pq")  # a scaled copy of it is the same model
    assert same["low"] == same["value"] == same["high"]


def test_the_slices_are_all_and_every_value_of_every_attribute_and_even_a_few_projects_have_an_interval(tmp_path: Path) -> None:
    benchmark, counts = make(tmp_path, [1, 2, 3])
    out = run(benchmark, counts, tmp_path, baseline=random_counts(9, seed=2))
    assert list(obj(out["slices"])) == ["all", "split=train", "split=validation"]
    assert obj(obj(out["slices"])["split=validation"])["projects"] == 2
    for key in ("all", "split=validation"):
        m = metric(out, key, "pq")
        assert isinstance(m["low"], float) and isinstance(m["high"], float) and isinstance(m["value"], float) and m["low"] <= m["high"]


def similar(counts: NDArray[np.float64], seed: int) -> NDArray[np.float64]:
    """A slightly different model on the same tiles: a few more matches on some of them."""
    other = counts.copy()
    other[:, TILE_COUNTS.index("tp")] += np.random.default_rng(seed).integers(0, 2, len(counts))
    other[:, TILE_COUNTS.index("sum_iou")] += other[:, TILE_COUNTS.index("tp")] - counts[:, TILE_COUNTS.index("tp")]
    return other


def test_an_interval_is_the_same_every_time_and_covers_the_value(tmp_path: Path) -> None:
    benchmark, base = make(tmp_path, list(range(1, 41)))
    better = similar(base, 1)
    first, second = run(benchmark, better, tmp_path, baseline=base), run(benchmark, better, tmp_path, baseline=base)
    assert first == second
    for name in ("pq", "sq", "rq", "px_iou"):
        m = metric(first, "all", name)
        value, low, high = m["value"], m["low"], m["high"]
        assert isinstance(value, float) and isinstance(low, float) and isinstance(high, float)
        assert low <= value <= high and high - low < 0.2
    assert obj(obj(first["slices"])["split=train"])["projects"] == 20


def test_doubling_every_count_changes_nothing_and_another_model_gets_its_own_gap(tmp_path: Path) -> None:
    benchmark, base = make(tmp_path, list(range(1, 21)), 4)
    model = similar(base, 2)
    a = metric(run(benchmark, model, tmp_path, baseline=base), "all", "pq")
    b = metric(
        run(benchmark, model * 2, tmp_path, baseline=base * 2), "all", "pq"
    )  # every count doubled: the ratios, so the gap and its interval, are the same
    assert a == b
    other = metric(run(benchmark, random_counts(80, seed=5), tmp_path, baseline=base), "all", "pq")
    assert other["low"] != a["low"]


def test_the_gap_to_a_similar_model_is_far_narrower_than_to_an_unrelated_one(tmp_path: Path) -> None:
    benchmark, base = make(tmp_path, list(range(1, 41)), per_project=4)
    model = similar(base, 3)
    near, far = (
        metric(run(benchmark, model, tmp_path, baseline=base), "all", "pq"),
        metric(run(benchmark, model, tmp_path, baseline=random_counts(160, seed=8)), "all", "pq"),
    )
    assert (
        isinstance(near["low"], float)
        and isinstance(near["high"], float)
        and isinstance(far["low"], float)
        and isinstance(far["high"], float)
    )
    assert isinstance(near["value"], float) and near["low"] <= near["value"] <= near["high"]
    assert near["high"] - near["low"] < (far["high"] - far["low"]) / 2  # the difficulty the two share cancels


def test_identical_projects_have_no_spread(tmp_path: Path) -> None:
    benchmark = write_repo(tmp_path, list(range(1, 11)), 1)
    counts = np.tile(random_counts(1), (10, 1))
    m = metric(run(benchmark, counts, tmp_path, baseline=np.tile(random_counts(1, seed=7), (10, 1))), "all", "pq")
    assert m["low"] == m["value"] == m["high"]


def test_slices_have_to_be_of_whole_projects(tmp_path: Path) -> None:
    write_repo(tmp_path, [1, 2], 2)
    tiles = pq.read_table(tmp_path / "benchmarks" / "b" / "tiles.parquet").to_pydict()
    tiles["split"][0] = "test"  # one tile of project 1 in another split
    pq.write_table(pa.table(tiles), tmp_path / "benchmarks" / "b" / "tiles.parquet")
    with pytest.raises(SystemExit, match="whole projects"):
        load_benchmark(tmp_path / "benchmarks" / "b")


def write_scores(path: Path, benchmark: Benchmark, counts: NDArray[np.float64]) -> None:
    columns = {
        n: pa.array(counts[:, i], pa.int32() if n in ("tp", "fp", "fn", "px_tp", "px_fp", "px_fn") else pa.float32())
        for i, n in enumerate(TILE_COUNTS)
    }
    pq.write_table(pa.table({"project_id": pa.array(benchmark.projects, pa.int32()), "tile_id": benchmark.tile_ids, **columns}), path)


def test_the_tile_scores_have_every_tile_once_and_are_read_in_the_order_of_the_benchmark(tmp_path: Path) -> None:
    benchmark, counts = make(tmp_path, [1, 2], 2)
    scores = tmp_path / "scores.parquet"
    write_scores(scores, benchmark, counts)
    assert np.allclose(tile_counts(benchmark, scores), counts, rtol=1e-6)
    pq.write_table(pa.table({k: v[::-1] for k, v in pq.read_table(scores).to_pydict().items()}), scores)  # the file in another order
    assert np.allclose(tile_counts(benchmark, scores), counts, rtol=1e-6)
    pq.write_table(pa.table({k: v[:3] for k, v in pq.read_table(scores).to_pydict().items()}), scores)
    with pytest.raises(SystemExit, match="lacks the tile"):
        tile_counts(benchmark, scores)
    pq.write_table(pa.table({k: v + v[:1] for k, v in pq.read_table(scores).to_pydict().items()}), scores)
    with pytest.raises(SystemExit, match="twice"):
        tile_counts(benchmark, scores)


def test_the_scorer_commit_is_refused_when_the_tree_is_dirty(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)

    git("init", "-q")
    code = tmp_path / "code.py"
    code.write_text("a = 1\n")
    git("add", "code.py")
    git("commit", "-q", "-m", "x", "--no-gpg-sign")
    assert len(scorer_commit(code)) == 40
    code.write_text("a = 2\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        scorer_commit(code)


def with_groups(folder: Path, groups: dict[str, list[str]]) -> Benchmark:
    meta = json.loads((folder / "benchmark.json").read_text())
    meta["slice_by"][0]["groups"] = groups
    (folder / "benchmark.json").write_text(json.dumps(meta))
    return load_benchmark(folder)


def test_a_group_of_values_is_a_slice_of_its_own_next_to_the_values(tmp_path: Path) -> None:
    write_repo(tmp_path, [1, 2, 3, 4], 2, split={1: "validation", 2: "train", 3: "test", 4: "train"})
    benchmark = with_groups(tmp_path / "benchmarks" / "b", {"held-out": ["validation", "test"]})
    out = run(benchmark, random_counts(8), tmp_path)
    slices = obj(out["slices"])
    assert list(slices) == ["all", "split=test", "split=train", "split=validation", "split=held-out"]
    assert obj(slices["split=held-out"])["projects"] == 2 and obj(slices["split=held-out"])["tiles"] == 4
    assert obj(slices["split=train"])["projects"] == 2


def test_a_group_has_to_be_values_of_the_attribute_under_a_name_that_is_none_of_them(tmp_path: Path) -> None:
    write_repo(tmp_path, [1, 2], 2, split={1: "validation", 2: "train"})
    folder = tmp_path / "benchmarks" / "b"
    bad_groups: list[dict[str, list[str]]] = [{"validation": ["validation", "train"]}, {"held-out": ["test"]}, {"held-out": []}]
    for bad in bad_groups:
        with pytest.raises(SystemExit, match="held-out|validation"):
            with_groups(folder, bad)
