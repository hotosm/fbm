# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "timm>=1.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio", "affine", "pyarrow", "scipy", "scikit-image"]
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
# runs ON the GPU pod after train_worker.py and before predict_worker.py; launch.py ships it with the same packages as predict_worker.py.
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
from pathlib import Path

from predictions.models.by_dataset import ByDataset
from training.hot_worker.checkpoint import write_json
from training.hot_worker.config import from_saved
from training.hot_worker.runlog import RunLog
from training.sweep import PLAIN, STRIDED, TILES, sweep_model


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
    log = RunLog(out)
    found, own = sweep_model(model, cfg, log)
    metrics[STRIDED] = {**found.record, "thresholds": own, "sweep_px": model.grid, "tiles": TILES}
    write_json(out / "metrics.json", metrics)
    write_json(out / "pq_sweep_strided.json", found.trail)
    log(f"strided sweep on {TILES} training tiles, checked on {TILES} others: {found.seconds / 60:.1f} min")


if __name__ == "__main__":
    main()
