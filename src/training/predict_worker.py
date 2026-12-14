# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio", "affine", "pyarrow", "scipy", "scikit-image"]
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
# runs ON the GPU pod after train_worker.py; launch.py ships it with pipeline/, predictions/, inference/ and training/hot_worker/ next to it.
"""Strided predictions of the model that was just trained, on every tile of the dataset it was trained on: `out/predictions/<id>/{channels,polygons}.parquet`.

    uv run predict_worker.py out

Everything it needs is in `out/`: `config.json` (the dataset and its revision, the device and the processes of the training run), `dinov3_decoder_best.pt` and, from the weighted sweep
in `metrics.json`, the watershed settings. The windows are 170 px apart (`predictions.strided`) and are blended into the tiles, so the files are the ones
that `generate-predictions` makes, ready for the predictions repo, only with the tile borders predicted with the neighbours around them. The tiles of every split are in them.
"""

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

from predictions.run import run, worker_pool
from predictions.strided import StridedStream

BATCH = 16  # tiles per batch of the stream, as `generate-predictions`
SETTINGS = "panoptic_tuned_strided"  # the key of metrics.json that holds the watershed settings tuned on the strided maps (sweep_worker.py)
FALLBACK = "panoptic_tuned_weighted"  # the tuned settings of the single tiles, when that sweep did not run


def main() -> None:
    out = Path(sys.argv[1])
    config = json.loads((out / "config.json").read_text())
    metrics: dict[str, dict[str, dict[str, float]]] = json.loads((out / "metrics.json").read_text())
    thresholds = (metrics.get(SETTINGS) or metrics.get(FALLBACK) or {}).get(
        "thresholds", {}
    )  # a run without a sweep predicts with the model's defaults
    importlib.import_module("predictions.models")  # registers the models
    from predictions.model import REGISTRY

    model = REGISTRY["by-dataset"].from_args(
        argparse.Namespace(weights=str(out / "dinov3_decoder_best.pt"), threshold=[f"{name}={value}" for name, value in thresholds.items()])
    )
    source = config["dataset"] if Path(config["dataset"]).is_dir() else f"hub:{config['dataset']}@{config['revision'] or ''}"
    from pipeline.layout import open_dataset

    with worker_pool(model, int(config["procs"])) as pool:  # before the dataset is opened: reading parquet starts threads
        dataset = open_dataset(source)
        stream = StridedStream(dataset, model)
        report = run(model, stream, out, "strided", source, BATCH, int(config["procs"]), config["device"] or None, pool)
    shutil.rmtree(
        out / ".work", ignore_errors=True
    )  # the finished parts, which the two files now hold; they would be copied off the pod too
    print(
        f"strided predictions: {report.tiles} tiles, {report.polygons} polygons, {report.seconds / 60:.1f} min -> {report.channels_file.parent}",
        flush=True,
    )


if __name__ == "__main__":
    main()
