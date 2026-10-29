"""Measure the translation of a tile's labels that best matches the model's buildings.

From `best_shift` in dinov3-hot `notebooks/Categories.ipynb`: if a tile was traced against misregistered
imagery, one translation applied to every label polygon should raise the tile IoU against the predictions.

1. Take the buildings the model found in the tile from a prediction set (`pipeline.predictions`; no model runs here). Rasterise
   the labels on a grid padded by the maximum shift. They are cut to the tile, so nothing outside it shifts in; the
   padding lets a building move past the tile edge while the window slides.
2. Try every whole-pixel shift within +-MAX_SHIFT_M and compute the tile IoU of labels vs predictions.
3. Keep the best shift only if it beats no shift by at least MIN_SHIFT_GAIN, otherwise the shift is zero.

The step only measures: it returns the labels unchanged. Moving them is `pipeline.realign`, which runs after every tile
is measured, because a building that crosses a tile border must move as one piece, by a shift smoothed over its
neighbourhood, and a tile alone cannot do that.

Confidence is the tile IoU after the (possibly zero) shift, 1.0 when neither labels nor predictions have a
building in the tile. Tiles are never dropped. `info` has `iou_before`, `iou_after` and the measured shift
`east_m`/`north_m` (all null when there is no building in the tile).
"""

from dataclasses import dataclass

import cv2
import numpy as np
import rasterio
from numpy.typing import NDArray

from pipeline.base import Building, StepResult, TileMeta
from pipeline.dataset import rasterise
from pipeline.predictions import PredictionSet

MAX_SHIFT_M = 6.0
MIN_SHIFT_GAIN = 0.02
INFO_KEYS = ("iou_before", "iou_after", "east_m", "north_m")


def _iou_surface(om: NDArray[np.bool_], pm: NDArray[np.bool_], k: int) -> NDArray[np.float64]:
    """IoU of the predictions `pm` (h x w) with the labels `om` (padded by k px) moved dx px right and dy px down, at
    [dy + k, dx + k] for every dy, dx in -k..k; nan where neither has a building.

    The overlap of all shifts is one cross-correlation (cv2 does it with an FFT), and the labels' area inside each shifted
    window is a box sum, so the surface costs a few passes over the tile instead of one per shift."""
    h, w = pm.shape
    # c[u, v] = overlap of pm with the window of om starting at row u, column v, which is the shift (dy, dx) = (k - u, k - v)
    overlap = np.rint(cv2.matchTemplate(om.astype(np.float32), pm.astype(np.float32), cv2.TM_CCORR))[::-1, ::-1]
    cum = np.pad(om.cumsum(0, dtype=np.int64).cumsum(1), ((1, 0), (1, 0)))
    labels = (cum[h:, w:] - cum[:-h, w:] - cum[h:, :-w] + cum[:-h, :-w])[::-1, ::-1]
    union = labels + int(pm.sum()) - overlap
    return np.where(union > 0, overlap / np.maximum(union, 1), np.nan)


@dataclass(frozen=True)
class AlignShift:
    """Pipeline step: measure how far all of the tile's labels have to move to line up with the buildings of `predictions`."""

    predictions: PredictionSet

    def __call__(self, image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
        """Pipeline step: measure how far all of the tile's labels have to move to line up with the buildings the model sees.

        Measures:
          - iou_before: tile IoU (overlap / union of building pixels) between the labels and the model's predicted
            buildings, as given
          - the IoU for every whole-pixel shift of all labels within +-MAX_SHIFT_M (6 m) east/north; the best one is
            iou_after, at offset east_m/north_m

        Result (never drops a tile, never changes the labels):
          - no building in labels or predictions, or no labels at all (no prediction is read) -> confidence 1.0, all info
            null: no evidence about the shift
          - best shift gains < MIN_SHIFT_GAIN (0.02 IoU) over no shift -> confidence iou_before, east_m = north_m = 0
          - else -> confidence iou_after, shift (east_m, north_m)
        A low confidence flags a tile whose labels disagree with the imagery even at the best shift (missing or extra
        buildings, or a bad prediction); `pipeline.realign` also weighs a tile's shift by it.
        """
        if not buildings:  # nothing to shift
            return StepResult(buildings=buildings, confidence=1.0, info=dict.fromkeys(INFO_KEYS))
        h, w = meta.height, meta.width
        t = meta.transform
        lat = (meta.south + meta.north) / 2
        px_e, px_n = t.a * 111_320 * np.cos(np.radians(lat)), -t.e * 110_540  # metres per pixel
        # k: max shift in pixels, using the smaller pixel size so the search covers at least MAX_SHIFT_M both ways
        k = int(np.ceil(MAX_SHIFT_M / min(px_e, px_n)))

        # pm: the predicted buildings on the tile grid
        pm = self.predictions.mask(meta)
        # om: labels on a grid padded by k px on each side, so the window can slide past the tile edge
        om = rasterise([b.geometry for b in buildings], (h + 2 * k, w + 2 * k), t * rasterio.Affine.translation(-k, -k))

        shifts = np.arange(-k, k + 1)
        surf = _iou_surface(om, pm, k)
        before = surf[k, k]  # centre of the surface = no shift
        if np.isnan(before):
            return StepResult(buildings=buildings, confidence=1.0, info=dict.fromkeys(INFO_KEYS))
        a, b = np.unravel_index(np.nanargmax(surf), surf.shape)
        if surf[a, b] - before < MIN_SHIFT_GAIN:
            info = {"iou_before": float(before), "iou_after": float(before), "east_m": 0.0, "north_m": 0.0}
            return StepResult(buildings=buildings, confidence=float(before), info=info)

        info = {
            "iou_before": float(before),
            "iou_after": float(surf[a, b]),
            "east_m": float(shifts[b] * px_e),
            "north_m": float(-shifts[a] * px_n),
        }
        return StepResult(buildings=buildings, confidence=float(surf[a, b]), info=info)

