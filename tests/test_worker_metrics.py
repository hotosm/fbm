from collections.abc import Sequence

import numpy as np
import torch
from hot_worker.metrics import (
    PanopticPool,
    PixelMetrics,
    match_buildings,
    shared_array,
    summary,
)
from hot_worker.preprocess import Label, tile_targets
from numpy.typing import NDArray
from worker_data import SIZE, TILE, label_box

from predictions.watersheds import InteriorVector

DEFAULT = InteriorVector()  # the watershed that the scores of this recipe's models are made with

LABELS = [label_box(4, 4, 28, 28), label_box(36, 36, 60, 60)]


def probabilities(labels: Sequence[Label]) -> NDArray[np.float32]:
    """The target maps as float probabilities: what a perfect model predicts."""
    return tile_targets(labels, TILE, SIZE, 1.0).astype(np.float32) / np.float32(255)


def test_a_perfect_prediction_matches_every_building() -> None:
    tp, fp, fn, iou_sum = match_buildings(probabilities(LABELS), LABELS, TILE, DEFAULT)
    assert (tp, fp, fn) == (2, 0, 0)
    assert iou_sum / tp > 0.8


def test_a_missing_prediction_is_a_false_negative_and_an_extra_one_a_false_positive() -> None:
    tp, fp, fn, _ = match_buildings(probabilities(LABELS[:1]), LABELS, TILE, DEFAULT)
    assert (tp, fp, fn) == (1, 0, 1)
    tp, fp, fn, _ = match_buildings(probabilities(LABELS), LABELS[:1], TILE, DEFAULT)
    assert (tp, fp, fn) == (1, 1, 0)


def test_summary_is_segmentation_quality_times_recognition_quality() -> None:
    result = summary(np.array([8, 2, 2, 6.0]), tiles=5)
    assert result["sq"] == 0.75 and result["rq"] == 8 / 10
    assert abs(result["pq"] - 0.6) < 1e-9
    assert (result["tp"], result["fp"], result["fn"], result["tiles"]) == (8, 2, 2, 5)
    assert summary(np.zeros(4), tiles=0)["pq"] == 0


def test_pixel_metrics_of_a_perfect_and_of_an_empty_prediction() -> None:
    target = torch.from_numpy(tile_targets(LABELS, TILE, SIZE, 1.0)).float().unsqueeze(0) / 255  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
    perfect = (target - 0.5) * 40  # sigmoid(logits) ~ target
    metrics = PixelMetrics()
    metrics.update(perfect, target)
    result = metrics.result()
    assert all(result[name]["iou"] > 0.99 for name in ("interior", "vector"))
    empty = PixelMetrics()
    empty.update(torch.full_like(target, -20.0), target)
    assert empty.result()["interior"]["iou"] == 0


def test_the_pool_scores_tiles_from_shared_memory() -> None:
    maps = shared_array(np.float32, (3, 3, SIZE, SIZE))
    maps[:] = probabilities(LABELS)
    with PanopticPool(maps, procs=2) as pool:
        jobs = [(i, LABELS, TILE, DEFAULT) for i in range(3)]
        counts = np.sum(pool.submit(jobs).get(), 0)
        assert (counts[0], counts[1], counts[2]) == (6, 0, 0)
        assert (np.sum(pool.map(jobs), 0) == counts).all()


def test_the_pool_reads_uint8_maps_as_probabilities() -> None:
    maps = shared_array(np.uint8, (1, 3, SIZE, SIZE))
    maps[:] = tile_targets(LABELS, TILE, SIZE, 1.0)
    with PanopticPool(maps, procs=1) as pool:
        (tp, fp, fn, _) = pool.map([(0, LABELS, TILE, DEFAULT)])[0]
    assert (tp, fp, fn) == (2, 0, 0)


def test_tile_pieces_add_up_to_match_buildings() -> None:
    from hot_worker.metrics import tile_pieces

    maps = probabilities(LABELS)
    whole = match_buildings(maps, LABELS, TILE, DEFAULT)
    for below in (1, 10**6):  # every instance large, every instance small
        pieces = tile_pieces(maps, LABELS, TILE, DEFAULT, below)
        matched = int((pieces.ious > 0).sum())
        tp, fp, fn, iou_sum = pieces.large
        assert (tp + matched, fp + len(pieces.ious) - matched, fn - matched) == whole[:3]
        assert np.isclose(iou_sum + pieces.ious.sum(), whole[3])
        assert pieces.features.shape == (len(pieces.ious), 5)


def test_maps_with_a_margin_of_neighbours_score_as_the_tile_alone() -> None:
    margin = 8
    plain = match_buildings(probabilities(LABELS), LABELS, TILE, DEFAULT)
    padded = np.pad(probabilities(LABELS), ((0, 0), (margin, margin), (margin, margin)))
    assert match_buildings(padded, LABELS, TILE, DEFAULT, margin) == plain
    maps = shared_array(np.float32, (2, 3, SIZE + 2 * margin, SIZE + 2 * margin))
    maps[:] = padded
    with PanopticPool(maps, procs=1, margin=margin) as pool:
        assert pool.map([(0, LABELS, TILE, DEFAULT), (1, LABELS, TILE, DEFAULT)]) == [plain, plain]


def test_a_sample_with_a_margin_has_the_size_of_its_tile() -> None:
    from hot_worker.tune import Sample

    sample = Sample(np.zeros((1, 3, SIZE + 16, SIZE + 16), np.uint8), [], np.ones(1), margin=8)
    assert sample.size == SIZE and Sample(np.zeros((1, 3, SIZE, SIZE), np.uint8), [], np.ones(1)).size == SIZE
