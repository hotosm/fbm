from pathlib import Path

import cv2
import numpy as np
import pytest
from hot_worker.metrics import shared_array
from hot_worker.preprocess import tile_targets
from hot_worker.runlog import RunLog
from hot_worker.tune import Sample, draw_samples, sweep
from worker_data import TILE, label_box

from predictions.watersheds import WATERSHEDS


def test_the_two_samples_are_ascending_and_share_no_tile() -> None:
    first, second = draw_samples(100, 30, seed=0)
    assert len(first) == len(second) == 30
    assert list(first) == sorted(first) and list(second) == sorted(second)
    assert not set(first) & set(second)


def test_a_small_split_is_cut_in_two_halves() -> None:
    first, second = draw_samples(9, 3000, seed=0)
    assert len(first) == len(second) == 4
    assert set(first) | set(second) <= set(range(9))


def test_the_samples_depend_on_the_seed_only() -> None:
    assert np.array_equal(draw_samples(100, 30, 1)[0], draw_samples(100, 30, 1)[0])
    assert not np.array_equal(draw_samples(100, 30, 1)[0], draw_samples(100, 30, 2)[0])


def test_the_logistic_fit_separates_two_clouds() -> None:
    from hot_worker.tune import fit_logistic

    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 1, (200, 2)), rng.normal(3, 1, (200, 2))])
    y = np.r_[np.zeros(200), np.ones(200)]
    bias, w = fit_logistic(x, y, np.ones(400))
    assert ((bias + x @ w >= 0) == (y == 1)).mean() > 0.9
    assert (w > 0).all()


def test_the_keep_rule_keeps_the_pieces_that_match() -> None:
    from hot_worker.metrics import Pieces
    from hot_worker.tune import fit_keep_rule, keep_below, keep_score

    rng = np.random.default_rng(0)
    pieces = []
    for _ in range(40):  # small pieces: the ones whose second feature is high match a building
        f = rng.uniform(0, 1, (6, 5))
        pieces.append(Pieces((3, 1, 2, 2.4), f, np.where(f[:, 1] > 0.5, 0.7, 0.0)))
    weights = np.ones(len(pieces))
    rule, score = fit_keep_rule(pieces, weights, keep_below(256))
    assert rule["keep_max_area"] == keep_below(256) == 150  # a quarter of the area of the 512 px maps' 600
    keep_all = keep_score(pieces, weights, [np.ones(6, bool) for _ in pieces])
    keep_none = keep_score(pieces, weights, [np.zeros(6, bool) for _ in pieces])
    assert score["pq"] > max(keep_all["pq"], keep_none["pq"])
    assert rule["keep_max"] > abs(rule["keep_ring"])


@pytest.mark.parametrize("kind", ["contact", "depth", "vector", "interior-vector"])
def test_the_sweep_runs_for_every_kind_of_watershed(kind: str, tmp_path: Path) -> None:
    labels = [label_box(40, 40, 120, 120), label_box(160, 140, 230, 220)]
    interior, vector_x, vector_y = tile_targets(labels, TILE, 512, 1.0)
    perimeter = cv2.morphologyEx(interior, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))  # for the kinds with a perimeter map
    stack = {
        "interior-vector": [interior, vector_x, vector_y],
        "vector": [interior, perimeter, vector_x, vector_y],
    }.get(kind, [interior, perimeter, interior])  # contact and depth: the interior again as the third map
    maps = shared_array(np.uint8, (3, WATERSHEDS[kind].outputs, 512, 512))
    maps[:] = np.stack(stack)
    sample = Sample(maps, [(labels, TILE)] * 3, np.ones(3))
    watershed = WATERSHEDS[kind]()
    found = sweep(sample, lambda: sample, 2, RunLog(tmp_path), watershed.at_size(512))
    assert set(found.thresholds) >= set(watershed.tunable)
    assert ("keep_rule" in found.record) == watershed.has_keep_rule()
    assert 0 <= found.checked_pq <= 1 and 0 <= found.tuned_pq <= 1
