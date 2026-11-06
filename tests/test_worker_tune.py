import numpy as np
from hot_worker.tune import draw_samples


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


class FakeDataset:
    def select_columns(self, _):
        return self


class FakeSplit:
    """What `training_sample` reads of a WindowedTiles: two projects of 500 tiles, the second weighted 0.25."""

    def __init__(self):
        self.ds, self.cfg = FakeDataset(), None
        self.indices = np.arange(1000)
        self.keys = [(1 if i < 500 else 2, i, 0) for i in range(1000)]
        self.weights = {2: (0.25, 0.25, 0.25)}


def test_the_validation_sample_counts_the_projects_by_their_weights() -> None:
    from hot_worker.data import training_sample

    sample = training_sample(FakeSplit(), 200, seed=0)  # pyright: ignore[reportArgumentType]
    assert len(sample.indices) == 200 and list(sample.indices) == sorted(set(sample.indices))
    second = int((sample.indices >= 500).sum())
    assert (
        30 < second < 75
    )  # about 40 (200 * 0.25 / 1.25), a little more as tiles are drawn without replacement; 100 if weights were ignored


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
