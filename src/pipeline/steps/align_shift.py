"""Shift all label polygons of a tile by the translation that best matches the model's buildings.

From `best_shift` in dinov3-hot `notebooks/Categories.ipynb`: if a tile was traced against misregistered
imagery, one translation applied to every label polygon should raise the tile IoU against the predictions.

1. Predict building polygons (model -> watershed -> vectorize) and rasterise them on the tile grid. Rasterise
   the *unclipped* labels on a grid padded by the maximum shift, so buildings just outside the tile can shift in.
2. Try every whole-pixel shift within +-MAX_SHIFT_M and compute the tile IoU of labels vs predictions.
3. Apply the best shift only if it beats no shift by at least MIN_SHIFT_GAIN.

Confidence is the tile IoU after the (possibly zero) shift, 1.0 when neither labels nor predictions have a
building in the tile. Tiles are never dropped. `info` has `iou_before`, `iou_after` and the applied shift
`east_m`/`north_m` (all null when there is no building in the tile).

The model runs on a static batch of 8, so `run.py` calls `align_shift.prefetch` once per chunk to predict all
of it at once; a tile that wasn't prefetched is predicted on its own.
"""

from functools import cache

import numpy as np
import onnxruntime as ort
import rasterio
import shapely
from rasterio.features import rasterize

from inference.model import SIZE, load_session, predict_image_maps, predict_maps
from inference.postprocess import maps_to_polygons
from pipeline.base import GeoJSON, StepResult, TileMeta

MAX_SHIFT_M = 6.0
MIN_SHIFT_GAIN = 0.02
CRS = "EPSG:4326"
INFO_KEYS = ("iou_before", "iou_after", "east_m", "north_m")

_maps: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}  # tile key -> (mask_prob, distance), filled by prefetch


@cache
def _session() -> ort.InferenceSession:
    return load_session()


def _prefetch(images: list[np.ndarray], metas: list[TileMeta]) -> None:
    _maps.clear()
    tiles = [(im, m) for im, m in zip(images, metas, strict=True) if im.shape[:2] == (SIZE, SIZE)]
    if tiles:
        masks, distances = predict_maps(_session(), [im for im, _ in tiles])
        _maps.update({m.key: (mp, d) for (_, m), mp, d in zip(tiles, masks, distances, strict=True)})


def _mask(geoms: list, shape: tuple[int, int], transform: "rasterio.Affine") -> np.ndarray:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return rasterize(geoms, out_shape=shape, transform=transform).astype(bool)


def _label_polygons(geojson: GeoJSON) -> list:
    geoms = [shapely.geometry.shape(f["geometry"]) for f in geojson["features"] if f.get("geometry")]
    return [g for g in geoms if g.geom_type in ("Polygon", "MultiPolygon")]


def align_shift(image: np.ndarray, geojson: GeoJSON, meta: TileMeta) -> StepResult:
    """Pipeline step: move all of the tile's labels together to line up with the buildings the model sees.

    Measures:
      - iou_before: tile IoU (overlap / union of building pixels) between the labels and the model's predicted
        buildings, as given
      - the IoU for every whole-pixel shift of all labels within +-MAX_SHIFT_M (6 m) east/north; the best one is
        iou_after, at offset east_m/north_m

    Action (never drops a tile):
      - no building in labels or predictions -> keep labels, confidence 1.0, all info null
      - best shift gains < MIN_SHIFT_GAIN (0.02 IoU) over no shift -> keep labels, confidence iou_before,
        east_m = north_m = 0
      - else -> translate every label polygon by (east_m, north_m), confidence iou_after
    Confidence is therefore how well the final labels match the model; a low value flags a tile whose labels
    disagree with the imagery even after alignment (missing/extra buildings, or a bad prediction).
    """
    h, w = meta.height, meta.width
    t = meta.transform
    lat = (meta.south + meta.north) / 2
    px_e, px_n = t.a * 111_320 * np.cos(np.radians(lat)), -t.e * 110_540  # metres per pixel
    # k: max shift in pixels, using the smaller pixel size so the search covers at least MAX_SHIFT_M both ways
    k = int(np.ceil(MAX_SHIFT_M / min(px_e, px_n)))

    # pm: predicted buildings on the tile grid (from prefetch if available, else predicted now)
    mask_prob, distance = _maps.pop(meta.key, None) or predict_image_maps(_session(), image)
    pm = _mask(list(maps_to_polygons(mask_prob, distance, t, CRS).geometry), (h, w), t)
    # om: labels on a grid padded by k px on each side, so buildings just outside the tile can shift in
    om = _mask(_label_polygons(geojson), (h + 2 * k, w + 2 * k), t * rasterio.Affine.translation(-k, -k))

    shifts = np.arange(-k, k + 1)
    surf = np.full((len(shifts), len(shifts)), np.nan)  # nan: no building on either side
    for a, dy in enumerate(shifts):
        for b, dx in enumerate(shifts):
            win = om[k - dy : k - dy + h, k - dx : k - dx + w]  # labels moved dx px right, dy px down
            union = (win | pm).sum()
            if union:
                surf[a, b] = (win & pm).sum() / union
    before = surf[k, k]  # centre of the surface = no shift
    if np.isnan(before):
        return StepResult(geojson=geojson, confidence=1.0, info=dict.fromkeys(INFO_KEYS))
    a, b = np.unravel_index(np.nanargmax(surf), surf.shape)
    if surf[a, b] - before < MIN_SHIFT_GAIN:
        info = {"iou_before": float(before), "iou_after": float(before), "east_m": 0.0, "north_m": 0.0}
        return StepResult(geojson=geojson, confidence=float(before), info=info)

    # Pixel shift -> degrees (t.e is negative, so a positive dy row shift moves south), applied to every polygon
    dx, dy = int(shifts[b]) * t.a, int(shifts[a]) * t.e
    features = [
        {**f, "geometry": shapely.geometry.mapping(shapely.affinity.translate(shapely.geometry.shape(f["geometry"]), dx, dy))}
        if f.get("geometry")
        else f
        for f in geojson["features"]
    ]
    info = {
        "iou_before": float(before),
        "iou_after": float(surf[a, b]),
        "east_m": float(shifts[b] * px_e),
        "north_m": float(-shifts[a] * px_n),
    }
    return StepResult(geojson={**geojson, "features": features}, confidence=float(surf[a, b]), info=info)


align_shift.prefetch = _prefetch
