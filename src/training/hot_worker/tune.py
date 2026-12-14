"""The sweep over the watershed settings on a sample of the training tiles, each counted by the weight of its project.

This sweep runs on a random sample of the
tiles the model was trained on, where a project that counts for less in the loss counts for less in the panoptic quality too,
and it checks the settings it found on a second sample that it did not see. It works on plain arrays, so a run on a rented
machine and a model that was trained earlier go through the same code.
"""

import time
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from postprocess_vector import KEEP_FEATURES, REFERENCE_GRID

from .metrics import PanopticPool, Pieces, summary
from .preprocess import Label, TileXY
from .runlog import RunLog
from .validate import MIN_GAIN, Score, Thresholds, Trial, tune
from .watershed import Flowing, Watershed

TUNE_TILES = 3000  # tiles of the sample the settings are tuned on, and of the one they are checked on
ROUNDS = 6  # rounds over the settings; they may end far from the defaults (a ViT-S model: footprint_interior 0.83, from 0.28)


class Sample(NamedTuple):
    maps: NDArray[np.uint8]  # (tiles, 4, S, S), in shared memory
    labels: list[tuple[Sequence[Label], TileXY]]  # of each tile, and its coordinates
    weights: NDArray[np.float64]  # (tiles,) the weight of the tile's project
    margin: int = 0  # px of the tile's neighbours around each map (the strided predictions); 0 for the maps of a tile alone

    @property
    def size(self) -> int:
        """The side of the tile in px of its maps: what the watershed settings are scaled to."""
        return self.maps.shape[-1] - 2 * self.margin


def draw_samples(tiles: int, count: int, seed: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Positions, ascending, of two samples of `count` tiles out of `tiles` that share none (fewer when the split is small)."""
    order = np.random.default_rng(seed).permutation(tiles)
    count = min(count, tiles // 2)
    return np.sort(order[:count]), np.sort(order[count : 2 * count])


def defaults(watershed: Watershed, size: int) -> Thresholds:
    """The settings the sweep starts from, for maps of `size` px."""
    return watershed.at_size(size).thresholds()


def tune_weighted(sample: Sample, procs: int, log: RunLog, watershed: Watershed) -> tuple[Thresholds, Score, list[Trial]]:
    """The settings with the best weighted panoptic quality on the sample, their score, and every setting tried with its score."""
    with PanopticPool(sample.maps, procs, sample.margin) as pool:

        def score(thresholds: Thresholds) -> Score:
            return weighted_score(pool, sample, thresholds, watershed)

        return tune(score, defaults(watershed, sample.size), log, ROUNDS)


def score_weighted(sample: Sample, settings: Sequence[Thresholds], procs: int, watershed: Watershed) -> list[Score]:
    """The weighted panoptic quality on the sample at each of the settings."""
    with PanopticPool(sample.maps, procs, sample.margin) as pool:
        return [weighted_score(pool, sample, thresholds, watershed) for thresholds in settings]


def weighted_score(pool: PanopticPool, sample: Sample, thresholds: Thresholds, watershed: Watershed) -> Score:
    at = watershed.at_size(sample.size).with_settings(thresholds)
    counts = np.array(pool.map([(i, labels, xy, at) for i, (labels, xy) in enumerate(sample.labels)]), np.float64)
    return summary(sample.weights @ counts, len(sample.labels))


# ---------------------------------------------------------------- the keep rule

KEEP_BELOW = 600  # px of a 512 px map: instances smaller than this are kept or dropped by the keep rule (the larger ones are always kept)
KEEP_L2 = 1e-2  # the ridge on the standardised weights of the logistic regression
KEEP_CUTS = np.round(np.arange(0.05, 0.96, 0.01), 2)  # probabilities tried as the cut between dropping and keeping


def keep_below(size: int) -> int:
    """KEEP_BELOW for maps of `size` px: the same area on the ground."""
    return round(KEEP_BELOW * (size / REFERENCE_GRID) ** 2)


def keep_pieces(sample: Sample, thresholds: Thresholds, procs: int, watershed: Flowing) -> list[Pieces]:
    """Each tile's instances at `thresholds` with min_instance_area at its default (no gate), split at `keep_below`."""
    size = sample.size
    default = watershed.at_size(size)
    at = default.with_settings({**thresholds, "min_instance_area": default.flow.min_instance_area})
    with PanopticPool(sample.maps, procs, sample.margin) as pool:
        return pool.pieces([(i, labels, xy, at, keep_below(size)) for i, (labels, xy) in enumerate(sample.labels)])


def keep_score(pieces: Sequence[Pieces], weights: NDArray[np.float64], keep: Sequence[NDArray[np.bool_]]) -> Score:
    """The weighted panoptic quality when every large instance and the small ones marked in `keep` (one array per tile) are kept."""
    counts = np.zeros((len(pieces), 4))
    for t, (tile, kept) in enumerate(zip(pieces, keep, strict=True)):
        ious = tile.ious[kept]
        tp, fp, fn, iou_sum = tile.large
        matched = int((ious > 0).sum())
        counts[t] = (tp + matched, fp + len(ious) - matched, fn - matched, iou_sum + ious.sum())
    return summary(weights @ counts, len(pieces))


def fit_logistic(x: NDArray[np.float64], y: NDArray[np.float64], weights: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    """Bias and weights (on the raw features) of a weighted logistic regression with a small ridge, by Newton's method."""
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = np.hstack([np.ones((len(x), 1)), (x - mean) / scale])
    beta = np.zeros(z.shape[1])
    ridge = np.diag([0.0] + [KEEP_L2 * weights.sum()] * x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))
        step = np.linalg.solve(z.T @ (z * (weights * p * (1 - p))[:, None]) + ridge, z.T @ (weights * (y - p)) - ridge @ beta)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    w = beta[1:] / scale
    return float(beta[0] - w @ mean), w


def fit_keep_rule(pieces: Sequence[Pieces], weights: NDArray[np.float64], below: int) -> tuple[Thresholds, Score]:
    """The keep rule fitted to the small instances of a sample (does an instance match a labelled building?), with the cut that gives the
    best weighted panoptic quality on the same sample: the keep_* settings (for instances under `below` px), and that score."""
    x = np.vstack([tile.features for tile in pieces])
    y = np.concatenate([tile.ious > 0 for tile in pieces]).astype(np.float64)
    w = np.concatenate([np.full(len(tile.ious), weight) for tile, weight in zip(pieces, weights, strict=True)])
    if len(np.unique(y)) < 2:  # nothing to learn from: keep every small instance
        return {"keep_max_area": 0}, keep_score(pieces, weights, [np.ones(len(tile.ious), bool) for tile in pieces])
    bias, coef = fit_logistic(x, y, w)
    best: tuple[Score, float] | None = None
    for cut in KEEP_CUTS:
        shifted = bias - float(np.log(cut / (1 - cut)))
        score = keep_score(pieces, weights, [shifted + tile.features @ coef >= 0 for tile in pieces])
        if best is None or score["pq"] > best[0]["pq"]:
            best = (score, shifted)
    assert best is not None
    rule: Thresholds = {"keep_max_area": below, "keep_bias": round(best[1], 4)}
    rule.update({f"keep_{name}": round(float(c), 4) for name, c in zip(KEEP_FEATURES, coef, strict=True)})
    return rule, best[0]


def with_keep_rule(thresholds: Thresholds, rule: Thresholds, watershed: Flowing, size: int) -> Thresholds:
    """`thresholds` for maps of `size` px with the keep rule in place of the min area (back at its default, where the gate does nothing)."""
    return {**thresholds, "min_instance_area": watershed.at_size(size).flow.min_instance_area, **rule}


# ---------------------------------------------------------------- the whole sweep


class Sweep(NamedTuple):
    """What a sweep found, as `metrics.json` records it (`record`), and the settings it tried."""

    thresholds: Thresholds
    record: dict[str, object]
    trail: list[Trial]
    seconds: float
    tuned_pq: float  # on the tune tiles
    checked_pq: float  # on the check tiles


def sweep(tune_sample: Sample, check: Callable[[], Sample], procs: int, log: RunLog, watershed: Watershed) -> Sweep:
    """Tune the watershed settings on `tune_sample`, and check them against the defaults on the sample that `check` makes after the first is freed. A watershed with a
    keep rule (the vector one) also gets the rule fitted at the tuned settings, which is used when it beats the tuned min area on the check tiles. Maps with a margin
    (strided) are swept as they are scored."""
    started = time.time()
    size = tune_sample.size
    thresholds, best, trail = tune_weighted(tune_sample, procs, log, watershed)
    record: dict[str, object] = {}
    if watershed.has_keep_rule() and isinstance(watershed, Flowing):
        rule, rule_best = fit_keep_rule(keep_pieces(tune_sample, thresholds, procs, watershed), tune_sample.weights, keep_below(size))
        del tune_sample
        ruled = with_keep_rule(thresholds, rule, watershed, size)
        before, after, after_rule = score_weighted(check(), [defaults(watershed, size), thresholds, ruled], procs, watershed)
        use_rule = rule.get("keep_max_area", 0) > 0 and after_rule["pq"] > after["pq"] + MIN_GAIN
        log(
            f"keep rule {rule}: PQ {rule_best['pq']:.4f} on the tune tiles; on the check tiles {after_rule['pq']:.4f} against"
            f" {after['pq']:.4f} with min_instance_area {thresholds['min_instance_area']} -> {'used' if use_rule else 'not used'}"
        )
        if use_rule:
            thresholds, best, after = ruled, rule_best, after_rule
        record["keep_rule"] = {"rule": rule, "used": use_rule, "tuned_on": rule_best, "checked_on": after_rule}
    else:
        del tune_sample
        before, after = score_weighted(check(), [defaults(watershed, size), thresholds], procs, watershed)
    record = {"thresholds": thresholds, "tuned_on": best, "checked_on": {"defaults": before, "tuned": after}, **record}
    log(
        f"sweep: PQ {trail[0]['pq']:.4f} at the defaults -> {best['pq']:.4f} at {thresholds}; on the check tiles: {before['pq']:.4f} -> {after['pq']:.4f}"
    )
    return Sweep(thresholds, record, trail, time.time() - started, best["pq"], after["pq"])
