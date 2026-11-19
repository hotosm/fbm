# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "geopandas", "polymetrics>=0.2.2", "pillow", "rasterio", "affine", "pyarrow", "scipy", "scikit-image", "segmentation-models-pytorch==0.3.4", "efficientnet-pytorch", "timm", "pretrainedmodels"]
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
"""Run the benchmark on a pod, snapshotting completed projects for collection."""

import os
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from finetune.cli import main

ARCHIVE = Path("out/finetune.tar")


def snapshot() -> None:
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path("finetune.tmp")
    with tarfile.open(temporary, "w") as tar:
        tar.add("benchmark", arcname="benchmark")
    temporary.replace(ARCHIVE)


def run() -> None:
    if ARCHIVE.exists():
        with tarfile.open(ARCHIVE) as tar:
            tar.extractall(".", filter="data")
    main(sys.argv[1:], scorer=os.environ["HOT_SCORER"], checkpoint=snapshot)
    snapshot()


if __name__ == "__main__":
    run()
