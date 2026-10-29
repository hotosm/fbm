"""Partial stubs for polymetrics.matching."""

from dataclasses import dataclass

import numpy as np
from geopandas import GeoDataFrame
from numpy.typing import NDArray

@dataclass(frozen=True, slots=True)
class Match:
    pred_idx: NDArray[np.int64]  # [k] matched prediction row indices
    truth_idx: NDArray[np.int64]  # [k] matched truth row indices
    iou: NDArray[np.float64]  # [k] IoU per matched pair
    iou_matrix: NDArray[np.float64]  # [n_pred, n_truth]

def match(preds: GeoDataFrame, truth: GeoDataFrame, iou_threshold: float = 0.5) -> Match: ...
