"""Partial stubs for sklearn.linear_model: `LogisticRegression` with the `C` and `max_iter` parameters this repo sets."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

class LogisticRegression:
    coef_: NDArray[np.float64]  # [n_classes or 1, n_features]; set by `fit`
    intercept_: NDArray[np.float64]  # [n_classes or 1]; set by `fit`
    def __init__(self, *, C: float = 1.0, max_iter: int = 100) -> None: ...
    def fit(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self: ...
