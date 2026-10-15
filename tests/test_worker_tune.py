import numpy as np
from hot_worker.tune import draw_samples


def test_the_two_samples_are_ascending_and_share_no_tile():
    first, second = draw_samples(100, 30, seed=0)
    assert len(first) == len(second) == 30
    assert list(first) == sorted(first) and list(second) == sorted(second)
    assert not set(first) & set(second)


def test_a_small_split_is_cut_in_two_halves():
    first, second = draw_samples(9, 3000, seed=0)
    assert len(first) == len(second) == 4
    assert set(first) | set(second) <= set(range(9))


def test_the_samples_depend_on_the_seed_only():
    assert np.array_equal(draw_samples(100, 30, 1)[0], draw_samples(100, 30, 1)[0])
    assert not np.array_equal(draw_samples(100, 30, 1)[0], draw_samples(100, 30, 2)[0])
