"""The learning rate at each optimizer step: constant, or a linear warmup and then a cosine decay.

The trainer counts the optimizer steps and sets the rate before each one; the count is saved in resume.pt, so a run that
goes on on another machine goes on at the same point of the schedule.
"""

import math

from .config import Config


def lr_at(step: int, total: int, cfg: Config) -> float:
    """The learning rate of optimizer step `step` (from 0) of `total`."""
    if cfg.schedule == "constant":
        return cfg.lr
    if step < cfg.warmup_steps:  # from 1% of the peak up to the peak
        return cfg.lr * (0.01 + 0.99 * step / cfg.warmup_steps)
    done = min(1.0, (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * 0.5 * (1 + math.cos(math.pi * done))
