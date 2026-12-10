# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "timm>=1.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "pillow", "rasterio", "pyarrow"]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]  # the default wheel is built for CUDA 13, which needs driver 580+; the rented machines have 570 (CUDA 12.8)
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# ///
# runs ON the GPU pod; launch.py ships this file with hot_worker/ and postprocess_vector.py next to it and starts it.
# the code is in hot_worker/; this file only holds the dependencies that `uv run` installs for it
from hot_worker.cli import main

if __name__ == "__main__":
    main()
