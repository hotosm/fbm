# Dataset HOT

Better labels for building segmentation: find the errors in a large building dataset, fix them, and measure whether models trained on the fixed data get better.

## The problem

A building segmentation model learns from labels: outlines of buildings drawn on aerial and drone imagery. The
[hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) dataset takes its labels from
OpenStreetMap, where volunteers traced them. Some are shifted off the imagery, some buildings are missing, some outlines are wrong. A
model trained on them learns those mistakes, and it cannot be fairly measured against them either.

## What this repo does

1. **Clean the dataset.** A pipeline reads one dataset version and writes the next, with the label errors it finds fixed. Every version is
   kept, so any two can be compared.
2. **Train one model on every version.** The architecture and recipe stay fixed (a frozen DINOv3 ViT-S/16 encoder and a small decoder), so a
   difference between two models comes from the data.
3. **Look at the result.** Predictions from every model are scored and can be browsed on a map next to the labels.

## Resources

| What | Where |
| --- | --- |
| Interactive visualization | [hot-map.heimdal.dev](https://hot-map.heimdal.dev) |
| Dataset | [LundAISociety/hot-building-segmentation](https://huggingface.co/datasets/LundAISociety/hot-building-segmentation) on Hugging Face |
| Golden set | [LundAISociety/golden-set](https://huggingface.co/spaces/LundAISociety/golden-set) on Hugging Face, where reviewers correct labels by hand |
| Models | [LundAISociety/dinov3-building-segmenter-by-dataset](https://huggingface.co/LundAISociety/dinov3-building-segmenter-by-dataset) on Hugging Face |
| Original data | [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) |

## Where things are

| Path | What |
| --- | --- |
| `src/pipeline` | dataset version in, next version out (`generate-dataset`) |
| `src/training` | training on a rented GPU (`train-model`) |
| `src/predictions` | run models over a dataset and score them (`generate-predictions`, `score-predictions`) |
| `src/inference` | predict buildings from a single image (`predict-hot`) |
| `scripts` | detectors for shifted, missing and wrong labels |
| `src/golden`, `create-golden-set` | a validation set whose labels a human corrected, and the editor for it |
| `map-inspector` | the web app behind the visualization |
| `rust` | the postprocessing that turns model output into building polygons |

## Try it

```bash
uv sync
uv run predict-hot image.tif     # -> image.geojson, the buildings with a score each
```

Needs the ONNX model first; the command says how to make it when it is missing.
