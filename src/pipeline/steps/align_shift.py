"""Shift all label polygons of a tile by the translation that best matches the model's buildings.

From `best_shift` in dinov3-hot `notebooks/Categories.ipynb`: if a tile was traced against misregistered
imagery, one translation applied to every label polygon should raise the tile IoU against the predictions.

1. Predict the buildings in the tile (model -> contact-dam watershed -> building mask). Rasterise
   the labels on a grid padded by the maximum shift. They are cut to the tile, so nothing outside it shifts in; the
   padding lets a building move past the tile edge while the window slides.
2. Try every whole-pixel shift within +-MAX_SHIFT_M and compute the tile IoU of labels vs predictions.
3. Apply the best shift only if it beats no shift by at least MIN_SHIFT_GAIN.

Confidence is the tile IoU after the (possibly zero) shift, 1.0 when neither labels nor predictions have a
building in the tile. A tile without labels is not predicted at all and counts as that case (about a third of the
dataset), so a tile the model would have found buildings in still gets confidence 1.0 and null info. Tiles are never dropped. `info` has `iou_before`, `iou_after` and the applied shift
`east_m`/`north_m` (all null when there is no building in the tile).

The model runs on a static batch of 8, so `run.py` calls `align_shift.prefetch` once per chunk to predict all
of it at once; a tile that wasn't prefetched is predicted on its own.
"""

from dataclasses import replace
from functools import cache

import cv2
import numpy as np
import onnxruntime as ort
import rasterio
import shapely
from rasterio.features import rasterize

from inference.model import SIZE, load_session, predict_image_maps, predict_maps
from inference.postprocess import building_mask
from pipeline.base import Building, StepResult, TileMeta

MAX_SHIFT_M = 6.0
MIN_SHIFT_GAIN = 0.02
INFO_KEYS = ("iou_before", "iou_after", "east_m", "north_m")

_maps: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # tile key -> (interior, boundary, contact), filled by prefetch


@cache
def _session() -> ort.InferenceSession:
    return load_session()


def _prefetch(images: list[np.ndarray], buildings: list[list[Building]], metas: list[TileMeta]) -> None:
    _maps.clear()
    # a tile without labels is not predicted: there is nothing to shift
    tiles = [(im, m) for im, b, m in zip(images, buildings, metas, strict=True) if b and im.shape[:2] == (SIZE, SIZE)]
    if tiles:
        interior, boundary, contact = predict_maps(_session(), [im for im, _ in tiles])
        _maps.update({m.key: (interior[k], boundary[k], contact[k]) for k, (_, m) in enumerate(tiles)})


def _mask(geoms: list, shape: tuple[int, int], transform: "rasterio.Affine") -> np.ndarray:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return np.asarray(rasterize(geoms, out_shape=shape, transform=transform), dtype=bool)


def _iou_surface(om: np.ndarray, pm: np.ndarray, k: int) -> np.ndarray:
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


def align_shift(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: move all of the tile's labels together to line up with the buildings the model sees.

    Measures:
      - iou_before: tile IoU (overlap / union of building pixels) between the labels and the model's predicted
        buildings, as given
      - the IoU for every whole-pixel shift of all labels within +-MAX_SHIFT_M (6 m) east/north; the best one is
        iou_after, at offset east_m/north_m

    Action (never drops a tile):
      - no building in labels or predictions, or no labels at all (the model is not run) -> keep labels,
        confidence 1.0, all info null
      - best shift gains < MIN_SHIFT_GAIN (0.02 IoU) over no shift -> keep labels, confidence iou_before,
        east_m = north_m = 0
      - else -> translate every label polygon by (east_m, north_m), confidence iou_after
    Confidence is therefore how well the final labels match the model; a low value flags a tile whose labels
    disagree with the imagery even after alignment (missing/extra buildings, or a bad prediction).
    """
    if not buildings:  # nothing to shift, and no need to run the model to find that out
        return StepResult(buildings=buildings, confidence=1.0, info=dict.fromkeys(INFO_KEYS))
    h, w = meta.height, meta.width
    t = meta.transform
    lat = (meta.south + meta.north) / 2
    px_e, px_n = t.a * 111_320 * np.cos(np.radians(lat)), -t.e * 110_540  # metres per pixel
    # k: max shift in pixels, using the smaller pixel size so the search covers at least MAX_SHIFT_M both ways
    k = int(np.ceil(MAX_SHIFT_M / min(px_e, px_n)))

    # pm: predicted buildings on the tile grid (from prefetch if available, else predicted now)
    pm = building_mask(*(_maps.pop(meta.key, None) or predict_image_maps(_session(), image)))
    # om: labels on a grid padded by k px on each side, so the window can slide past the tile edge
    om = _mask([b.geometry for b in buildings], (h + 2 * k, w + 2 * k), t * rasterio.Affine.translation(-k, -k))

    shifts = np.arange(-k, k + 1)
    surf = _iou_surface(om, pm, k)
    before = surf[k, k]  # centre of the surface = no shift
    if np.isnan(before):
        return StepResult(buildings=buildings, confidence=1.0, info=dict.fromkeys(INFO_KEYS))
    a, b = np.unravel_index(np.nanargmax(surf), surf.shape)
    if surf[a, b] - before < MIN_SHIFT_GAIN:
        info = {"iou_before": float(before), "iou_after": float(before), "east_m": 0.0, "north_m": 0.0}
        return StepResult(buildings=buildings, confidence=float(before), info=info)

    # Pixel shift -> degrees (t.e is negative, so a positive dy row shift moves south), applied to every polygon
    dx, dy = int(shifts[b]) * t.a, int(shifts[a]) * t.e
    shifted = [replace(b, geometry=shapely.affinity.translate(b.geometry, dx, dy)) for b in buildings]
    info = {
        "iou_before": float(before),
        "iou_after": float(surf[a, b]),
        "east_m": float(shifts[b] * px_e),
        "north_m": float(-shifts[a] * px_n),
    }
    return StepResult(buildings=shifted, confidence=float(surf[a, b]), info=info)


align_shift.prefetch = _prefetch  # pyright: ignore[reportFunctionMemberAccess]
