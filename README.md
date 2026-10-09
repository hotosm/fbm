# dataset-hot

This repo is for filtering the [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation)
dataset with different methods, finding and cleaning up label errors to increase the quality of the training data.

## Inference (`src/inference`)

One of those methods compares the labels against predictions from a pinned ONNX export of the
[dinov3-hot](https://github.com/lundaisociety/dinov3-hot) building segmentation model. The `inference`
package runs that model without torch: image -> mask -> building polygons.

## Pins

| What | Pin |
| --- | --- |
| Model code | `lundaisociety/dinov3-hot` @ `dee030e` |
| Checkpoint | `kshitijrajsharma/dinov3-hot-buildings` / `dinov3s_upernet_hot.ckpt` (ViT-S) |
| ONNX files | sha256 in `src/inference/model.py`, checked on load |
| Dataset | `LundAISociety/vhr-building-segmentation` (mirror of `hotosm/vhr-building-segmentation`) @ `5420a688` (tag `v1.0-hotosm`) |
| Preprocessing | mean/std + threshold 0.5 in `src/inference/model.py` (from `dinov3_hot/serve.py`) |

## Model files

`models/*.onnx*` are gitignored. To recreate them, from a dinov3-hot checkout at the pinned commit:

```bash
uv run dinov3-hot export -c conf/experiments/v5s.yaml \
  --ckpt outputs/hf/dinov3s_upernet_hot.ckpt \
  --out ~/HOTdataset/dataset-hot/models/dinov3s_upernet_hot.onnx
```

The export is deterministic only up to toolchain versions; if the sha256 differs, update `MODEL_SHA256`
after checking the new export.

ONNX I/O: input `image` `[8, 3, 256, 256]` float32 (static batch 8), output `logits`
`[8, 3, 256, 256]` (mask, boundary, distance). Only the mask channel is used here.

## Usage

```bash
uv sync
uv run filter-hot --split train --out outputs/scores_train.csv
```

The CSV has one row per tile: `project_id, tile_x, tile_y, iou, gt_frac, pred_frac`. The labels are rasterised on the tile
grid for the comparison; the dataset stores no masks. `--dataset` picks the version (see below).

Single image (any size; >256px uses a Gaussian-blended sliding window):

```bash
uv run predict-hot path/to/image.png                       # -> path/to/image_mask.png (0/255)
uv run predict-hot image.tif --out mask.png --prob prob.npy  # also save float probabilities
```

## Python: image -> mask -> polygons

```python
import numpy as np, rasterio
from PIL import Image
from inference.model import load_session, predict_image_maps
from inference.postprocess import maps_to_polygons, instance_separate

session = load_session()
rgb = np.asarray(Image.open("tile.png").convert("RGB"))
mask_prob, distance = predict_image_maps(session, rgb)        # [H, W] each
mask = mask_prob > 0.5                                         # binary building mask
labels = instance_separate(mask_prob, distance)                # per-building instance ids
transform = rasterio.transform.from_bounds(west, south, east, north, rgb.shape[1], rgb.shape[0])
polys = maps_to_polygons(mask_prob, distance, transform, "EPSG:4326")  # GeoDataFrame
```

`postprocess.py` is a copy of the dinov3-hot watershed + vectorize/regularize step with the
`v5s.yaml` defaults; on 32 test tiles it produces the same polygons as the PyTorch pipeline.

## Pipeline (`src/pipeline`)

Runs a list of steps over every tile in a split. Each step lives in its own file in `src/pipeline/steps/`
and has the signature

```python
def my_step(image: np.ndarray, geojson: dict, meta: TileMeta) -> StepResult:  # StepResult(geojson, confidence, drop)
```

`image` is HWC uint8 RGB, `geojson` is the tile's label FeatureCollection (CRS84) as returned by the previous
step (one feature per building, with its `osm_id`), and `meta` has the tile key (`meta.key`), its bounds and
`meta.transform`, which maps pixels to lon/lat. Steps run in the order of `STEPS` in `src/pipeline/run.py`; a tile is
dropped at the first step that returns `drop=True`.

## Dataset layout (`src/pipeline/layout.py`)

The pipeline reads, and writes, a dataset version in one layout. Versions are numbered 0, 1, 2, ... and version n is
the tag `v<n>` of `LundAISociety/hot-building-segmentation`; version 0 is the original
[hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation) data.

```
manifest.json              the version, its projects, and the tile files with their row counts and key ranges
tiles/part-XXXXX.parquet   one row per tile: project_id, tile_x, tile_y, split, image, image_format, labels
```

A tile is identified by its key (`project_id`, `tile_x`, `tile_y`), and the files are sorted by it. A project is one
entry in the manifest (name, country, organisation, imagery URL, tile count, bounding box) plus a `project_id` on its
tiles. `labels` lists the buildings on the tile, each cut to the tile: `osm_id`, `geometry` (WKB, lon/lat) and
`is_clipped`. There is no mask column: the labels are the truth, and a mask is `pipeline.dataset.label_mask`.

```bash
uv run python scripts/convert_dataset.py <hotosm shards folder> 0 "v0 (original HOT dataset)" build/v0   # version 0
uv run run-pipeline --dataset build/v0 --split train --sample 100                                        # read a local version
```

`results.csv` has one row per tile with `dropped`, `dropped_by`, each step's confidence and its `info` dict as JSON; `labels.jsonl`
has the final GeoJSON for each kept tile. `dropped/` has the same two files for the dropped tiles, so they show up in the
viewer as their own source.

`--full-dataset` runs train, validation and test into `outputs/full_dataset/<split>/` and then writes the next version,
numbered one above the one it read, to `outputs/full_dataset/hf/` (`manifest.json`, `tiles/`, `README.md`): only the
kept tiles, with the labels the steps changed rebuilt as building pieces cut to their tile. Tiles the steps did not change
keep their stored pieces exactly. Upload it with

```bash
uv run hf auth login                                      # once, with a write token
uv run python scripts/upload_hf.py outputs/full_dataset/hf "Cleaned labels via pipeline"
```

This replaces the files of `main` of `LundAISociety/hot-building-segmentation` (`DATASET_REPO`) with the version and tags the
commit `v<version>`; earlier commits stay in the repo's history, and an existing tag is only moved with `--replace-tag`.
Set `DATASET_REVISION` in `src/inference/model.py` to the tag, or to the commit it printed, to make the pipeline read it.

Tiles are processed in chunks of `--batch` (default 64). A step can set a `prefetch(images, metas)` attribute,
which is called once per chunk before the step runs on its tiles, to batch expensive work like model inference.

### Steps

- `image_quality`: drops tiles that are mostly no-data padding (pure black/white, > 10%) or covered by bright,
  colourless haze/cloud (> 25%). Also records sharpness and contrast, which don't drop anything: their lowest
  values are mostly empty fields, not bad imagery. On 1000 train tiles it drops 6 (4 no-data, 2 haze).
- `align_shift`: shifts all label polygons of a tile by the whole-pixel translation (within ±6 m) that maximises
  tile IoU against the model's predicted buildings, if it gains at least 0.02 IoU. Confidence is the IoU after
  the shift. Ported from `best_shift` in dinov3-hot `notebooks/Categories.ipynb`. ~0.4 s/tile on CPU.

## Viewer (`src/viewer`)

First draft of a small web app for comparing the labels of two sources tile by tile and recording which one is better.

```bash
uv run viewer          # http://127.0.0.1:8787
```

A source is either a version of the HF dataset (a tag such as `v0`, or any branch or commit) or a local `outputs/**/` directory
with a `labels.jsonl` from `run-pipeline`. Tiles are matched by their key (`project_id`, `tile_x`, `tile_y`); a tile on only one side (e.g. dropped by
a cleaning step) is shown with the other side black. Images come from the HF side that has the tile, or from the
pinned revision. Each tile shows A, B and both overlaid; show tiles whose labels differ or that are only in one source, sorted by the label IoU between A and B or by how much the polygon or vertex counts differ. Hover the `i` for tile metadata
and each side's `results.csv` columns.

Keys: `j`/`k` move, `1` A, `2` B, `3` don't know, `0` clear. Ratings are appended to `outputs/preferences.jsonl`
(`choice` is the preferred source spec or `unsure`; last entry per tile wins). Ratings are stored under the tile key, so ratings
made before the key was (`tile_id`, `project_id`) are no longer matched to any tile.
