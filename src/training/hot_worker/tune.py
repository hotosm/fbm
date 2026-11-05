"""The sweep over the watershed settings on a sample of the training tiles, each counted by the weight of its project.

The sweep of `Validator.sweep` runs on the tiles validated on during training (also training tiles) and counts every tile alike. This one runs on a random sample of the
tiles the model was trained on, where a project that counts for less in the loss counts for less in the panoptic quality too,
and it checks the settings it found on a second sample that it did not see. It works on plain arrays, so a run on a rented
machine and a model that was trained earlier go through the same code.
"""

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from postprocess_vector import DEFAULT, TUNABLE

from .metrics import PanopticPool, summary
from .preprocess import Label, TileXY
from .runlog import RunLog
from .validate import Score, Thresholds, Trial, tune

TUNE_TILES = 3000  # tiles of the sample the settings are tuned on, and of the one they are checked on
ROUNDS = 6  # rounds over the settings; they may end far from the defaults (a ViT-S model: footprint_interior 0.83, from 0.28)


class Sample(NamedTuple):
    maps: NDArray[np.uint8]  # (tiles, 4, S, S), in shared memory
    labels: list[tuple[Sequence[Label], TileXY]]  # of each tile, and its coordinates
    weights: NDArray[np.float64]  # (tiles,) the weight of the tile's project


def draw_samples(tiles: int, count: int, seed: int) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Positions, ascending, of two samples of `count` tiles out of `tiles` that share none (fewer when the split is small)."""
    order = np.random.default_rng(seed).permutation(tiles)
    count = min(count, tiles // 2)
    return np.sort(order[:count]), np.sort(order[count : 2 * count])


def defaults(size: int) -> Thresholds:
    """The settings the sweep starts from, for maps of `size` px."""
    scaled = DEFAULT.scaled(size)
    return {name: getattr(scaled, name) for name in TUNABLE}


def tune_weighted(sample: Sample, procs: int, log: RunLog) -> tuple[Thresholds, Score, list[Trial]]:
    """The settings with the best weighted panoptic quality on the sample, their score, and every setting tried with its score."""
    with PanopticPool(sample.maps, procs) as pool:

        def score(thresholds: Thresholds) -> Score:
            return weighted_score(pool, sample, thresholds)

        return tune(score, defaults(sample.maps.shape[-1]), log, ROUNDS)


def score_weighted(sample: Sample, settings: Sequence[Thresholds], procs: int) -> list[Score]:
    """The weighted panoptic quality on the sample at each of the settings."""
    with PanopticPool(sample.maps, procs) as pool:
        return [weighted_score(pool, sample, thresholds) for thresholds in settings]


def weighted_score(pool: PanopticPool, sample: Sample, thresholds: Thresholds) -> Score:
    watershed = replace(DEFAULT.scaled(sample.maps.shape[-1]), **thresholds)
    counts = np.array(pool.map([(i, labels, xy, watershed) for i, (labels, xy) in enumerate(sample.labels)]), np.float64)
    return summary(sample.weights @ counts, len(sample.labels))
