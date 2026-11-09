# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub", "numpy", "shapely", "geopandas", "polymetrics>=0.2.2", "rasterio", "affine", "pyarrow", "scipy", "opencv-python-headless", "pillow"]
# ///
# runs ON the GPU pod after predict_worker.py; launch.py ships it with pipeline/ and predictions/ next to it.
"""Scores the strided predictions of the model that was just trained on every tile of its dataset, as the metrics repo wants them: `out/metrics.tar`.

    HOT_MODEL=<name> HOT_SCORER=<commit> uv run score_worker.py out

The benchmark is the dataset version the model was trained on, with all its tiles and projects, sliced by split (with held-out: validation and test together) and country (`predictions.score.write_benchmark`). The tar holds
`schema.json`, `benchmarks/<revision>/` and `models/<name>/{tile_scores,results}/<revision>`, ready to be copied into a clone of the metrics repo. The model's name and the commit of
this code come from the launcher, which knows them; the polygons' watershed settings from the prediction files.
"""

import json
import os
import shutil
import sys
import tarfile
from datetime import date
from pathlib import Path

from pipeline.layout import open_dataset
from predictions.format import SCHEMA_FILE
from predictions.score import (
    Labels,
    baseline_counts,
    load_benchmark,
    load_schema,
    polygon_settings,
    results,
    score_set,
    tile_counts,
    write_benchmark,
)


def main() -> None:
    out = Path(sys.argv[1])
    model, scorer = os.environ["HOT_MODEL"], os.environ["HOT_SCORER"]
    config = json.loads((out / "config.json").read_text())
    revision = config["revision"]
    if not revision:
        raise SystemExit("the dataset has no revision: a benchmark is a dataset version")
    source = config["dataset"] if Path(config["dataset"]).is_dir() else f"hub:{config['dataset']}@{revision}"
    dataset = open_dataset(source)
    root = out / "metrics"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    shutil.copy(SCHEMA_FILE, root / "schema.json")
    write_benchmark(
        dataset,
        root / "benchmarks" / revision,
        f"Lund AI Society {revision}",
        f"Dataset {revision}, sliced by split (with held-out: validation and test together) and country.",
    )
    benchmark, strided = load_benchmark(root / "benchmarks" / revision), out / "predictions" / "strided"
    report = score_set(strided, Labels(dataset), benchmark, model, int(config["procs"]))
    content = results(
        benchmark,
        load_schema(root / "schema.json"),
        tile_counts(benchmark, report.file),
        baseline_counts(benchmark, model),
        scorer=scorer,
        scored_at=date.today().isoformat(),
        settings=polygon_settings(strided),
    )
    (root / "models" / model / "results").mkdir(parents=True, exist_ok=True)
    (root / "models" / model / "results" / f"{revision}.json").write_text(json.dumps(content, indent=1) + "\n")
    with tarfile.open(out / "metrics.tar", "w") as tar:
        tar.add(root, arcname=".")
    shutil.rmtree(root)
    print(f"scored {report.scored} tiles of {report.tiles} in {report.seconds / 60:.1f} min -> {out / 'metrics.tar'}", flush=True)


if __name__ == "__main__":
    main()
