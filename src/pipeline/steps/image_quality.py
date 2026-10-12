"""Drop tiles whose image is unusable, whatever their labels.

Measured on the grey image (mean of RGB), over the pixels that aren't no-data:

- `nodata`: fraction of pixels that are pure black or pure white in every channel (OAM tiles outside the imagery
  footprint are padded with one of the two). Dropped above MAX_NODATA.
- `haze`: fraction of pixels that are bright and nearly colourless (grey > HAZE_GREY, max-min channel spread
  < HAZE_SPREAD), i.e. cloud or haze. White roofs count too (a dense tin-roof slum reaches ~0.2), so the
  threshold is high. Dropped above MAX_HAZE.
- `sharpness`: variance of the 4-neighbour Laplacian, and `contrast`: standard deviation of the grey values.
  Recorded only: on 1000 train tiles their lowest values are almost all empty fields and water, i.e. valid
  negatives, so they don't separate bad imagery from featureless ground.

Thresholds were picked by eye on 1000 random train tiles (seed 0): MAX_NODATA drops the 4 tiles with large padding
(next highest 0.034), MAX_HAZE the 2 blurriest hazy tiles. Blurry imagery in general is not caught here; it comes
per imagery source, so it's better judged per `imagery_url` than per tile.

`info` has all four measures plus `reason` (the measure that failed, or null). Confidence is 0.0 for a dropped
tile, else 1.0. Labels are passed through unchanged.
"""

import numpy as np

from pipeline.base import Building, StepResult, TileMeta

MAX_NODATA = 0.1
MAX_HAZE = 0.25
HAZE_GREY = 200
HAZE_SPREAD = 20
NODATA_LOW, NODATA_HIGH = 2, 253


def measure(image: np.ndarray) -> dict[str, float]:
    """Return `nodata`, `haze`, `sharpness` and `contrast` for an HxWx(3|4) uint8 tile (see module docstring)."""
    r, g, b = (image[..., c].astype(np.int16) for c in range(3))  # int16 so channel differences and the Laplacian can't overflow
    # elementwise over the channel planes: a reduction over the last axis of 3 is several times slower
    hi, lo = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    # No-data padding: every channel <= 2 (black) or every channel >= 253 (white)
    nodata = (hi <= NODATA_LOW) | (lo >= NODATA_HIGH)
    valid = ~nodata
    out = {"nodata": float(nodata.mean())}  # fraction of the whole tile
    if valid.sum() < 64:  # (almost) all padding: nothing left to measure, and nodata alone will drop it
        return out | {"haze": 0.0, "sharpness": 0.0, "contrast": 0.0}
    grey = (r + g + b) / 3
    # 4-neighbour Laplacian (left + right + up + down - 4*centre); `inner` keeps pixels whose whole stencil is valid,
    # so the edge of the padding doesn't register as a sharp edge
    lap = grey[1:-1, :-2] + grey[1:-1, 2:] + grey[:-2, 1:-1] + grey[2:, 1:-1] - 4 * grey[1:-1, 1:-1]
    inner = valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:] & valid[:-2, 1:-1] & valid[2:, 1:-1]
    # Haze/cloud: bright (grey > 200) and colourless (channel spread < 20); measured as a fraction of valid pixels
    hazy = (grey > HAZE_GREY) & (hi - lo < HAZE_SPREAD) & valid
    return out | {
        "haze": float(hazy.sum() / valid.sum()),
        "sharpness": float(lap[inner].var()) if inner.any() else 0.0,  # recorded only, never drops
        "contrast": float(grey[valid].std()),  # recorded only, never drops
    }


def image_quality(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:
    """Pipeline step: drop the tile if its imagery is unusable; never touches the labels.

    Measures (via `measure`):
      - nodata: fraction of pixels that are black/white padding outside the imagery footprint
      - haze:   fraction of valid pixels that are bright and colourless (cloud/haze)
      - sharpness, contrast: recorded in `info` for analysis only

    Action:
      - nodata > MAX_NODATA (0.1)  -> drop, reason "nodata"
      - else haze > MAX_HAZE (0.25) -> drop, reason "haze"
      - else keep
    A dropped tile gets confidence 0.0 and the pipeline skips the remaining steps for it; a kept tile gets
    confidence 1.0 and its buildings are passed on unchanged. `info` holds all four measures plus `reason`.
    """
    m = measure(image)
    # nodata is checked first, so a tile failing both is reported as "nodata"
    reason = "nodata" if m["nodata"] > MAX_NODATA else "haze" if m["haze"] > MAX_HAZE else None
    return StepResult(buildings=buildings, confidence=0.0 if reason else 1.0, drop=reason is not None, info=m | {"reason": reason})
