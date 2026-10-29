"""Partial stubs for polymetrics.metrics."""

import numpy as np
from numpy.typing import NDArray
from polymetrics.matching import Match

def map_scores_from(ious: NDArray[np.float64], scores: NDArray[np.float64] | None, n_truth: int) -> dict[str, float | None]: ...
def primary_from_match(m: Match, n_pred: int, n_truth: int) -> dict[str, float]: ...
