"""Mark the buildings a model sees but the labels lack, so that training leaves them out of the loss.

OSM mapping is often incomplete: a building that nobody traced is background in the targets, and the model is trained to
erase it. This step takes the buildings of a prediction set (`pipeline.predictions`; no model runs here) and finds the
ones the labels miss: a predicted building with a score of at least MIN_SCORE, of at least MIN_M2, of which the labels
cover at most MAX_COVERED. Each one, grown by BUFFER_PX tile pixels (so its border target is left out too) and cut to the
tile, is an `ignore` area of the result; `pipeline.final` writes them to `ignore.parquet` and training with `--ignore`
sets those pixels as not valid. The labels are never changed and tiles are never dropped.

Confidence is the share of the predicted building area that the labels do not miss (1.0 when the model sees nothing).
`info` has `missing` (how many) and `ignore_share` (the share of the tile that is ignored); a tile the prediction set does
not cover is left alone, with `info` {"covered": false}.

A final step: it must see the labels where they end up and in their final shape, so it runs after the other steps.
"""

from dataclasses import dataclass

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, StepResult, TileMeta
from pipeline.predictions import PredictionSet

MIN_SCORE = 0.6  # the mean probability inside the predicted building
MAX_COVERED = 0.1  # share of the predicted building that labels may cover for it to count as missing
MIN_M2 = 4.0
BUFFER_PX = 2.0  # tile pixels the ignore area reaches past the predicted outline


def _to_pixels(g: BaseGeometry, meta: TileMeta) -> BaseGeometry:
    t = ~meta.transform
    return shapely.affinity.affine_transform(g, [t.a, t.b, t.d, t.e, t.c, t.f])


def _to_lonlat(g: BaseGeometry, meta: TileMeta) -> BaseGeometry:
    t = meta.transform
    return shapely.affinity.affine_transform(g, [t.a, t.b, t.d, t.e, t.c, t.f])


@dataclass(frozen=True)
class Missing:
    """Pipeline step: the areas of the buildings of `predictions` that the labels miss (see the module docstring)."""

    predictions: PredictionSet

    def __call__(self, image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
        if meta.key not in self.predictions:
            return StepResult(buildings=buildings, confidence=1.0, info={"covered": False})
        predicted, scores = self.predictions.scored(meta.key)
        labels = shapely.union_all([_to_pixels(b.geometry, meta) for b in buildings]) if buildings else shapely.Polygon()
        m2_per_px = abs(meta.transform.a * meta.transform.e) * 111_320 * np.cos(np.radians((meta.south + meta.north) / 2)) * 110_540
        missing: list[BaseGeometry] = []
        total, missed = 0.0, 0.0
        for geometry, score in zip(predicted, scores, strict=True):
            px = _to_pixels(geometry, meta)
            area = px.area
            total += area
            if score < MIN_SCORE or area * m2_per_px < MIN_M2 or px.intersection(labels).area > MAX_COVERED * area:
                continue
            missed += area
            missing.append(px)
        if not missing:
            return StepResult(buildings=buildings, confidence=1.0 - missed / total if total else 1.0, info={"missing": 0, "ignore_share": 0.0})
        area = shapely.union_all([p.buffer(BUFFER_PX, join_style="mitre") for p in missing]).intersection(box(0, 0, meta.width, meta.height))
        parts = [p for p in shapely.get_parts(area) if p.geom_type == "Polygon" and not p.is_empty]
        info = {"missing": len(missing), "ignore_share": float(area.area / (meta.width * meta.height))}
        return StepResult(buildings=buildings, confidence=1.0 - missed / total, info=info, ignore=[_to_lonlat(p, meta) for p in parts])
