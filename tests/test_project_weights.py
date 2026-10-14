import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from training.project_weights import (
    FLOOR_BORDER,
    FLOOR_INTERIOR,
    FULL_PQ,
    LOW_PQ,
    PRIOR_BUILDINGS,
    Counts,
    build,
    instance_scores,
    ramp,
    read_counts,
    shrunk,
    weights_for,
)

MATCHES = pa.struct([("tp", pa.int32()), ("fp", pa.int32()), ("fn", pa.int32())])


def write_metrics(path: Path, tiles: list[tuple[int, float | None, tuple[int, int, int] | None]]) -> Path:
    """A metrics file of `score-predictions` reduced to what the weights read: (project, mean IoU of the tile's matches, (tp, fp, fn))."""
    table = pa.table(
        {
            "project_id": pa.array([project for project, _, _ in tiles], pa.int32()),
            "sq": pa.array([sq for _, sq, _ in tiles], pa.float32()),
            "polymetrics": pa.array([None if m is None else {"tp": m[0], "fp": m[1], "fn": m[2]} for _, _, m in tiles], MATCHES),
        }
    )
    pq.write_table(table, path)
    return path


def test_the_counts_of_a_project_add_up_the_matches_of_its_tiles(tmp_path):
    path = write_metrics(tmp_path / "m.parquet", [(1, 0.8, (4, 1, 0)), (1, 0.6, (6, 0, 2)), (2, None, None), (2, None, (0, 3, 0))])
    counts = read_counts(path)
    first, second = counts[1], counts[2]
    assert (first.tiles, first.tp, first.fp, first.fn) == (2, 10, 1, 2)
    assert first.iou_sum == pytest.approx(0.8 * 4 + 0.6 * 6)
    assert (second.tiles, second.tp, second.fp, second.fn, second.iou_sum) == (
        2,
        0,
        3,
        0,
        0,
    )  # a tile without a score counts for nothing, not for a miss
    assert first.buildings == 12 and first.f1 == pytest.approx(20 / 23) and first.sq == pytest.approx(0.68)
    assert first.pq == pytest.approx(first.f1 * first.sq) and second.pq == 0


def test_the_instance_score_is_the_mean_over_the_models():
    good = {1: Counts(10, 90, 10, 10, 72.0)}  # F1 .9, SQ .8: PQ .72
    bad = {1: Counts(10, 30, 35, 35, 15.0)}  # F1 .46..., SQ .5
    score = instance_scores([good, bad])[1]
    assert score.pq == pytest.approx((good[1].pq + bad[1].pq) / 2) and score.buildings == 100 and score.tiles == 10


def test_a_project_with_few_buildings_is_pulled_to_the_mean_and_one_with_many_stays():
    many = Counts(100, 1000, 0, 0, 800.0)  # PQ .8 on 1000 buildings
    few = Counts(1, 1, 0, 0, 0.8)  # PQ .8 on 1 building
    none = Counts(1, 0, 0, 5, 0)  # PQ 0 on 5 buildings
    pulled = shrunk(instance_scores([{1: many, 2: few, 3: none}]))
    mean = (1000 * 0.8 + 1 * 0.8) / 1006  # the PQ of all buildings, the prior
    assert abs(pulled[1] - 0.8) < 0.01  # the prior is a few per cent of 1000 buildings
    assert abs(pulled[2] - mean) < 0.01  # a single building says nothing about the project
    assert pulled[3] == pytest.approx((5 * 0 + PRIOR_BUILDINGS * mean) / (5 + PRIOR_BUILDINGS))  # and five missed ones little


def test_the_ramp_is_zero_below_low_one_above_full_and_linear_between():
    assert ramp(LOW_PQ - 0.05) == 0 and ramp(FULL_PQ + 0.2) == 1
    assert ramp((LOW_PQ + FULL_PQ) / 2) == pytest.approx(0.5)


def test_the_weights_run_from_their_floors_to_one_and_the_border_gets_the_lower_floor():
    assert weights_for(0.0) == {"interior": FLOOR_INTERIOR, "border": FLOOR_BORDER, "vector": FLOOR_BORDER}
    assert weights_for(FULL_PQ) == {"interior": 1.0, "border": 1.0, "vector": 1.0}
    middle = weights_for((LOW_PQ + FULL_PQ) / 2)
    assert FLOOR_BORDER < middle["border"] < middle["interior"] < 1


def test_the_file_names_every_project_with_its_score_and_weights(tmp_path):
    paths = [write_metrics(tmp_path / f"{i}.parquet", [(1, 0.8, (180, 20, 20)), (2, 0.3, (20, 160, 160))]) for i in range(2)]
    projects = {"1": {"name": "Careful", "country": "Kenya"}, "2": {"name": "Loose", "country": "Peru"}}
    result = build([read_counts(p) for p in paths], projects, [str(p) for p in paths])
    json.dumps(result)  # it is written as JSON
    careful, loose = result["projects"]["1"], result["projects"]["2"]
    assert careful["name"] == "Careful" and careful["country"] == "Kenya" and careful["tiles"] == 1 and careful["buildings"] == 200
    assert careful["weights"]["border"] > loose["weights"]["border"] and loose["weights"]["border"] < 1
    assert set(result["heuristic"]) == {"low_pq", "full_pq", "prior_buildings", "floor_interior", "floor_border"}


def test_a_nan_in_the_scores_counts_as_a_missing_value(tmp_path):
    path = write_metrics(tmp_path / "m.parquet", [(1, float("nan"), (4, 1, 0)), (1, 0.5, (6, 0, 0))])
    counts = read_counts(path)[1]
    assert counts.iou_sum == pytest.approx(0.5 * 6) and counts.pq == counts.pq  # a number, not NaN


def test_metrics_of_different_projects_are_refused(tmp_path):
    a = read_counts(write_metrics(tmp_path / "a.parquet", [(1, 0.5, (1, 0, 0)), (2, 0.5, (1, 0, 0))]))
    b = read_counts(write_metrics(tmp_path / "b.parquet", [(1, 0.5, (1, 0, 0))]))
    with pytest.raises(ValueError, match="same dataset version"):
        instance_scores([a, b])


def test_a_project_that_the_manifest_does_not_have_is_refused(tmp_path):
    counts = read_counts(write_metrics(tmp_path / "a.parquet", [(1, 0.5, (1, 0, 0)), (9, 0.5, (1, 0, 0))]))
    with pytest.raises(ValueError, match="9"):
        build([counts], {"1": {"name": "n", "country": "c"}}, [])
