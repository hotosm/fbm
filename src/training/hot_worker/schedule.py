"""The learning rate at each optimizer step: constant, or a linear warmup and then a cosine decay.

The trainer counts the optimizer steps and sets the rate before each one; the count is saved in resume.pt, so a run that
goes on on another machine goes on at the same point of the schedule.
"""

import math

from . import recipe


def lr_at(step: int, total: int) -> float:
    """The learning rate of optimizer step `step` (from 0) of `total`."""
    if recipe.LR_SCHEDULE == "constant":
        return recipe.LEARNING_RATE
    if step < recipe.WARMUP_STEPS:  # from 1% of the peak up to the peak
        return recipe.LEARNING_RATE * (0.01 + 0.99 * step / recipe.WARMUP_STEPS)
    done = min(1.0, (step - recipe.WARMUP_STEPS) / max(1, total - recipe.WARMUP_STEPS))
    return recipe.MIN_LR + (recipe.LEARNING_RATE - recipe.MIN_LR) * 0.5 * (1 + math.cos(math.pi * done))
