import math
from itertools import pairwise

from hot_worker.config import Config
from hot_worker.schedule import lr_at


def test_the_constant_schedule_is_the_learning_rate_at_every_step() -> None:
    cfg = Config(dataset="d", lr=5e-4, schedule="constant")
    assert {lr_at(step, 100, cfg) for step in (0, 50, 99, 150)} == {5e-4}


def test_the_cosine_schedule_warms_up_peaks_and_decays_to_the_lowest_rate() -> None:
    cfg = Config(dataset="d", lr=1e-3, schedule="cosine", warmup_steps=10, min_lr=1e-5)
    rates = [lr_at(step, 110, cfg) for step in range(111)]
    assert math.isclose(rates[0], 1e-5) and math.isclose(rates[5], 1e-3 * (0.01 + 0.99 * 0.5))
    assert math.isclose(rates[10], 1e-3) and max(rates) == rates[10]
    assert math.isclose(rates[60], (1e-3 + 1e-5) / 2)  # half way through the decay
    assert math.isclose(rates[110], 1e-5) and math.isclose(lr_at(500, 110, cfg), 1e-5)  # and it stays there
    assert all(a <= b for a, b in pairwise(rates[:11]))
    assert all(a >= b for a, b in pairwise(rates[10:]))


def test_no_warmup_starts_at_the_peak() -> None:
    cfg = Config(dataset="d", lr=1e-3, schedule="cosine", warmup_steps=0)
    assert math.isclose(lr_at(0, 100, cfg), 1e-3)
