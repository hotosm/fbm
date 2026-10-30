"""Turn the raw score of a detector into a confidence: the probability that the label at that spot is unreliable.

"Unreliable" is what the reviews of `votes.json` call a real problem (yes) or a case where not even a person can tell who is right
(cannot tell): either way the label is bad training data. The curve is a logistic in the raw score, fitted to the reviews of the
projects with sharp imagery (`fit_votes.py`) and stored in `calibration.json`. 364 reviews, 84% of them unreliable: a raw score of 0.2 gives
0.57, 0.5 gives 0.79 and 0.8 gives 0.91. Left out one project at a time it ranks issues with an AUC of 0.72 and beats always answering with the
mean (Brier 0.123 against 0.138). One curve for all kinds: a curve of its own for each was no better. The reviews are of issues that were
already flagged (and, in the second round, of the highest scoring ones), so the curve says little about issues with a raw score under about 0.15.
"""

# pyright: basic
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).with_name("calibration.json")
Curve = tuple[float, float]  # a and b of confidence = 1 / (1 + exp(-(a * raw + b)))


def fit(raw: "Sequence[float] | np.ndarray", unreliable: "Sequence[bool] | np.ndarray") -> Curve:
    """The logistic curve of the share of unreliable issues by raw score (Newton's method on the log likelihood)."""
    x, y = np.asarray(raw, float), np.asarray(unreliable, float)
    design = np.column_stack([x, np.ones_like(x)])
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ w))
        gradient = design.T @ (y - p) - 1e-3 * w  # a tiny ridge keeps the fit finite when the scores separate the reviews completely
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + 1e-3 * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])


def apply(curve: Curve, raw: float) -> float:
    a, b = curve
    return float(1 / (1 + np.exp(-(a * raw + b))))


def load(path: Path = CALIBRATION) -> Curve | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return float(data["a"]), float(data["b"])


def save(curve: Curve, note: str, path: Path = CALIBRATION) -> None:
    path.write_text(json.dumps({"a": round(curve[0], 4), "b": round(curve[1], 4), "note": note}, indent=1) + "\n")
