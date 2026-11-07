# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio", "affine", "pyarrow", "scipy"]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# ///
# runs ON the GPU pod after train_worker.py and before predict_worker.py; train.py ships it with the same packages as predict_worker.py.
"""The sweep of the watershed settings on strided predictions: `out/metrics.json["panoptic_tuned_strided"]`, which predict_worker.py then uses.

    uv run sweep_worker.py out

The sweep of the training (`hot_worker.tune`) tunes the settings on the maps of single tiles. The strided predictions (`predictions.strided`) are blends of windows with
the neighbours of each tile around it, smoother and without the seams, so the best settings can differ. This runs the same sweep (`tune.sweep`) on the blended maps of a
sample of the training tiles, scoring the buildings cut to the tile as the polygons are, and records the result next to the sweep of the single tiles. Everything it
needs is in `out/`: the dataset of `config.json` and the weights of the best epoch.
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from hot_worker.checkpoint import write_json
from hot_worker.config import from_saved
from hot_worker.data import Tiles, load_windowed
from hot_worker.metrics import shared_array
from hot_worker.runlog import RunLog
from hot_worker.tune import Sample, draw_samples, sweep
from hot_worker.weights import NEUTRAL
from postprocess_vector import DEFAULT

from predictions.format import LEVELS, SIZE
from predictions.models.by_dataset import ByDataset
from predictions.strided import MARGIN, StridedStream

TILES = 1000  # tiles of the sample the settings are tuned on, and of the one they are checked on: each needs about 9 windows predicted, which the single tiles do not
PLAIN = "panoptic_tuned_weighted"  # the settings the strided stream starts from (it only needs the network, not the watershed)
STRIDED = "panoptic_tuned_strided"


def in_model_px(thresholds: dict[str, float], own: int, grid: int) -> dict[str, float]:
    """The settings found on the strided maps, which are `grid` px a tile, in px of the model's own maps of `own` px, which is what `--threshold` takes: the model enlarges
    its maps to `grid` px and scales the lengths and areas of the settings with them."""
    scaled = replace(DEFAULT, **{name: type(getattr(DEFAULT, name))(value) for name, value in thresholds.items()}).scaled(own, grid)
    return {name: getattr(scaled, name) for name in thresholds}


def main() -> None:
    out = Path(sys.argv[1])
    saved = json.loads((out / "config.json").read_text())
    cfg = from_saved(saved)
    metrics = json.loads((out / "metrics.json").read_text())
    model = ByDataset.from_args(
        argparse.Namespace(
            weights=str(out / "dinov3_decoder_best.pt"),
            threshold=[f"{k}={v}" for k, v in metrics.get(PLAIN, {}).get("thresholds", {}).items()],
        )
    )
    model.load(saved.get("device") or None)
    from pipeline.layout import open_dataset

    train = load_windowed(cfg, "train")
    stream = StridedStream(open_dataset(cfg.dataset if Path(cfg.dataset).is_dir() else f"hub:{cfg.dataset}@{cfg.revision or ''}"), model)
    log = RunLog(out)

    def sample(positions: np.ndarray) -> Sample:
        order = sorted((int(i) for i in positions), key=lambda i: train.keys[i])  # by project and column, as the stream wants them
        keys = [train.keys[i] for i in order]
        # what the watershed is given when the polygons are made: the stored channels of the strided predictions, decoded
        decoded = [model.watershed.decoded(levels.astype(np.float32) / np.float32(LEVELS - 1), levels.shape[-1] * model.grid // SIZE) for levels in stream.levels_of(keys)]
        maps = shared_array(np.uint8, (len(decoded), *decoded[0].shape))
        for i, one in enumerate(decoded):
            maps[i] = one
        tiles = Tiles(train.ds, train.indices[order], cfg)
        weights = np.array([train.weights.get(key[0], NEUTRAL)[0] for key in keys])
        return Sample(maps, tiles.labels_of(0, len(tiles)), weights, MARGIN * maps.shape[-1] // (SIZE + 2 * MARGIN))

    tune_at, check_at = draw_samples(len(train), TILES, cfg.seed)
    found = sweep(sample(tune_at), lambda: sample(check_at), cfg.procs, log)
    metrics[STRIDED] = {
        **found.record,
        "thresholds": in_model_px(found.thresholds, model.out_size, model.grid),
        "sweep_px": model.grid,
        "tiles": len(tune_at),
        "check_tiles": len(check_at),
    }
    write_json(out / "metrics.json", metrics)
    write_json(out / "pq_sweep_strided.json", found.trail)
    log(f"strided sweep on {len(tune_at)} training tiles, checked on {len(check_at)} others: {found.seconds / 60:.1f} min")


if __name__ == "__main__":
    main()
