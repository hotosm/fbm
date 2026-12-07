# Dataset HOT

Better labels for building segmentation: find the errors in a large building dataset, fix them, and measure whether models trained on the fixed data get better.

## The problem

A building segmentation model learns from labels: outlines of buildings drawn on aerial and drone imagery. The
[hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) dataset takes its labels from
OpenStreetMap, where volunteers traced them. Some are shifted off the imagery, some buildings are missing, some outlines are wrong. A
model trained on them learns those mistakes, and it cannot be fairly measured against them either.

## What this repo does

1. **Clean the dataset.** Steps look for label errors and only propose changes. People decide in a review viewer, and a compile step
   applies what was approved and writes the next version. Every version is kept, so any two can be compared.
2. **Train one model on every version.** The architecture and recipe stay fixed (a frozen DINOv3 ViT-L/16 encoder on the native 256 px tile and a
   small decoder; the earlier models used the ViT-S/16 or a ConvNeXt-L), so a difference between two models comes from the data.
3. **Look at the result.** Every model predicts every tile of the benchmark with overlapping (strided) windows, and the predictions are stored per tile. They are scored per project on the inner part of each tile, weighted by the square root of a project's labels, with 80% intervals for the difference to a baseline model (v1.0-a) over projects, and on the whole benchmark or only its held-out tiles (validation and test), and can be browsed on a map next to the labels.

## Resources

| What | Where |
| --- | --- |
| Interactive visualization | [hot-map.heimdal.dev](https://hot-map.heimdal.dev) |
| Dataset | [LundAISociety/hot-building-segmentation](https://huggingface.co/datasets/LundAISociety/hot-building-segmentation) on Hugging Face |
| Golden set | [LundAISociety/golden-set](https://huggingface.co/spaces/LundAISociety/golden-set) on Hugging Face, where reviewers correct labels by hand |
| Models | [LundAISociety/hot-models](https://huggingface.co/LundAISociety/hot-models) on Hugging Face, one folder per model |
| Predictions | [LundAISociety/hot-building-predictions](https://huggingface.co/datasets/LundAISociety/hot-building-predictions) on Hugging Face, the strided channels of every model per tile |
| Scores | [LundAISociety/hot-metrics](https://huggingface.co/datasets/LundAISociety/hot-metrics) on Hugging Face, the benchmarks, the schema of the metrics and every model's results |
| Original data | [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) |

## Where things are

| Path | What |
| --- | --- |
| `src/pipeline` | dataset version in, next version out (`generate-dataset`, `compile-dataset`, `upload-dataset`) |
| `src/pipeline/steps` | the steps that propose changes: missing, shifted, rotated, ghost and wrongly split or merged labels |
| `src/pipeline/review` | findings, votes, the scan, the compile and the benchmark |
| `src/training` | training on a rented GPU (`train-model`): trains, tunes the postprocessing, makes the strided predictions and scores on the pod, and uploads the model, predictions and scores |
| `src/predictions` | run models over a dataset and score them (`generate-predictions`, `score-predictions`), or over a single image (`generate-predictions image`) |
| `src/inference` | the postprocessing that turns model output into building instances, shared by training and predictions |
| `scripts` | the ONNX export of the model that `generate-predictions image` runs |
| `create-golden-set` | the editor for the golden set, a validation set whose labels a human corrected |

The web app behind the visualization is in the hot-map project.

## Window layouts

`generate-predictions` lays windows of 256 px over each project and blends them into the tiles. How far apart they are trades accuracy for time. Scores of `v1.1-d+` (validation / test PQ, every building counted, none cut at a tile edge: `scripts/seam_eval.py`); seconds for 25 tiles on 2 vCPU / 4 GB (ONNX, fp32):

| Layout | Flags | Windows per 25 tiles | PQ val / test | CPU time |
|---|---|---|---|---|
| 4:1 (as up to v1.1-d) | `--stride 170` | 100 | 0.6484 / 0.5481 | not timed (about twice the next) |
| 2:1 (default) | `--stride 224` | 49 | 0.6480 / 0.5455 | 173 s |
| 1.68:1 | `--stride 224x250` | 42 | not scored for `v1.1-d+`; on `v1.1-d` 0.007-0.010 below 100 windows | not timed |
| 1:1 + merge | `--aligned`, then `scripts/seam_eval.py` | 25 | 0.6397 / 0.5266 (0.6196 / 0.5029 without the merge) | 93 s |

`--aligned` puts one window on each tile and no margin; the buildings across a tile edge are cut there, and `scripts/seam_eval.py` joins the pieces (and the polygons that nearly touch across a seam) when it scores. The merge is not part of `generate-predictions`.

## Try it

```bash
uv sync
uv run generate-predictions image image.tif     # -> image.geojson, the buildings with a score each
```

Needs the ONNX model first (`onnx/` in the model's folder of a `hot-models` clone next to this repo); the command says how to make it when it is missing.
