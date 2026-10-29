from pathlib import Path

from hot_worker.runlog import RunLog
from hot_worker.validate import Score, Thresholds, moved, tune
from postprocess_vector import TUNABLE, Settings


def quiet_log(tmp_path: Path) -> RunLog:
    return RunLog(tmp_path)


def test_a_probability_moves_by_an_amount_and_stays_inside_the_range() -> None:
    assert moved(0.28, 0.1) == 0.38
    assert moved(0.9, 0.2) == 0.95
    assert moved(0.1, -0.2) == 0.01


def test_a_count_moves_by_a_share_of_itself_and_stays_positive() -> None:
    assert moved(60, 0.1) == 72
    assert moved(60, -0.2) == 36
    assert moved(1, -0.2) == 1


def test_tune_climbs_to_the_best_setting_and_records_every_try(tmp_path: Path) -> None:
    def score(thresholds: Thresholds) -> Score:  # best at footprint_interior = 0.48, flat in the rest
        return {"pq": 1 - abs(thresholds["footprint_interior"] - 0.48)}

    start: Thresholds = {name: getattr(Settings(), name) for name in TUNABLE}
    best, result, trail = tune(score, start, quiet_log(tmp_path))
    assert abs(best["footprint_interior"] - 0.48) < 0.06
    assert result["pq"] > score(start)["pq"]
    assert trail[0]["th"] == start and len(trail) > 1
    assert all(best[name] == start[name] for name in TUNABLE if name != "footprint_interior")


def test_tune_keeps_the_start_when_nothing_gains(tmp_path: Path) -> None:
    start: Thresholds = {name: getattr(Settings(), name) for name in TUNABLE}
    best, result, trail = tune(lambda _: {"pq": 0.5}, start, quiet_log(tmp_path))
    assert best == start and result["pq"] == 0.5
    assert len(trail) == 1 + len(TUNABLE) * 6  # one round: every setting moved six ways, nothing gained
