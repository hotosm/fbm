# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "timm>=1.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "geopandas", "polymetrics>=0.2.2", "pillow", "rasterio", "affine", "pyarrow", "scipy", "scikit-image", "segmentation-models-pytorch==0.3.4", "efficientnet-pytorch", "timm", "pretrainedmodels"]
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
# runs ON the GPU pod, one stage for each model, started by ship_pod.py, which ships it with training/ship.py and the packages that uses.
"""One model of the model repo, shipped from the pod: swept on training tiles, predicted strided on every tile of the dataset version, scored, and uploaded (`training.ship`).

    HOT_DATASET=hub:<repo>@<revision> HOT_SCORER=<commit> HOT_PROCS=<n> uv run ship_worker.py <model>

The work goes to `out/` (small files such as `<model>.settings.json` are copied off the pod by the launcher), the benchmark and the scores to `metrics/`, which are made here: a pod has no clone of the metrics repo.
The predictions, the scores and the manifest entry are uploaded to the hub from here. A model that is in the manifest is skipped, so a run that is started again goes on where it was.
With HOT_CHECK=1 nothing is uploaded and nothing is skipped: the scores come back as `out/<model>.metrics.tar`, for comparing a model that is shipped already with the same model on another machine.
"""

import os
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

from training import ship


def main() -> None:
    name = sys.argv[1]
    Path("metrics").mkdir(exist_ok=True)
    Path("out").mkdir(exist_ok=True)
    available = ship.catalogue(HfApi())
    if name not in available:
        sys.exit(f"no model {name} in the model repo that can be run: {', '.join(available)}")
    check = os.environ.get("HOT_CHECK") == "1"
    failed = ship.ship_models(
        [name],
        available,
        os.environ["HOT_DATASET"],
        Path("metrics"),
        Path("out"),
        int(os.environ["HOT_PROCS"]),
        "cuda",
        os.environ["HOT_SCORER"],
        not check,
    )
    if check and not failed:  # the scores are small enough to copy off the pod: the launcher compares them with the ones on the hub
        with tarfile.open(Path("out") / f"{name}.metrics.tar", "w") as tar:
            tar.add(Path("metrics") / "models" / name, arcname=f"models/{name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
