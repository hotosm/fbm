# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub", "pyarrow", "numpy", "pillow", "rasterio", "shapely"]
# ///
# runs ON the GPU pod after score_worker.py; launch.py ships it with pipeline/ next to it.
"""Puts the strided predictions of the model that was just trained into the predictions repo, from the pod, where the 4 GB are not behind a slow link: `predictions/<model>/`.

    HOT_MODEL=<name> HOT_PREDICTIONS_REPO=<repo> uv run upload_worker.py out

It also writes `out/prediction.json` (the channels of the files and the dataset version they are for), small enough to copy off the pod, from which the launcher adds the manifest entry once the
model itself is in the model repo (the entry names the model's commit there). Nothing is uploaded when HOT_PREDICTIONS_REPO is empty.
"""

import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi

from pipeline.layout import open_dataset


def main() -> None:
    out = Path(sys.argv[1])
    model, target = os.environ["HOT_MODEL"], os.environ["HOT_PREDICTIONS_REPO"]
    config = json.loads((out / "config.json").read_text())
    revision = config["revision"]
    source = config["dataset"] if Path(config["dataset"]).is_dir() else f"hub:{config['dataset']}@{revision}"
    dataset = open_dataset(source)
    repo = str(dataset.manifest["dataset"]["repo"])
    folder = out / "predictions" / "strided"
    metadata = pq.ParquetFile(folder / "channels.parquet").schema_arrow.metadata or {}
    api = HfApi()
    entry = {
        "repo": repo,
        "revision": revision,
        "label": revision,
        "tiles": len(dataset),
        "commit": api.dataset_info(repo, revision=revision).sha,
    }
    (out / "prediction.json").write_text(
        json.dumps({"channels": metadata[b"channels"].decode().split(","), "dataset": entry}, indent=1) + "\n"
    )
    if target:
        api.upload_folder(
            repo_id=target,
            repo_type="dataset",
            folder_path=str(folder),
            path_in_repo=f"predictions/{model}",
            commit_message=f"{model}: strided predictions on {revision}",
        )
    print(f"predictions of {model}: {'uploaded to ' + target if target else 'not uploaded'}", flush=True)


if __name__ == "__main__":
    main()
