# dataset-hot

This repo is for filtering the [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation)
dataset with different methods, finding and cleaning up label errors to increase the quality of the training data.

## Inference (`src/inference`)

One of those methods compares the labels against predictions from the
[dinov3-building-segmenter-v1](https://huggingface.co/LundAISociety/dinov3-building-segmenter-v1) model: a frozen DINOv3
ViT-S/16 with a trained decoder that predicts three maps per tile (interior seeds, building perimeters, contact dams). The
`inference` package runs its ONNX export without torch: image -> three maps -> building instances (a marker-controlled
watershed, with the contact dams keeping touching buildings apart).

## Pins

| What | Pin |
| --- | --- |
| Model | `LundAISociety/dinov3-building-segmenter-v1` @ `136405b2` (the `onnx/` folder) |
| ONNX files | sha256 in `src/inference/model.py`, checked on load |
| Backbone | `facebook/dinov3-vits16-pretrain-lvd1689m`, inside the ONNX file |
| Dataset | `LundAISociety/hot-building-segmentation` (`DATASET_REVISION` in `src/inference/model.py`) |
| Preprocessing | ImageNet mean/std in `src/inference/model.py`; the model upsamples a 256 px tile to 512 px itself |
| Post-processing | the thresholds of `src/inference/postprocess.py`, from dinov3-hot's `lundai/feat/asymmetric-loss` branch |

## Model files

The ONNX files are downloaded from the model repo on first use into `models/<revision>/` (git-ignored) and checked against
their checksums. They were made by `scripts/export_onnx.py`, which rebuilds the model from the decoder weights in the repo and
the backbone on the hub and checks the export against PyTorch; it needs torch and transformers, which the pipeline does not:

```bash
<python with torch, transformers, onnx, onnxscript> scripts/export_onnx.py <out dir> --revision <model repo revision>
```

To use a new export, upload its `onnx/` files to the model repo and update `MODEL_REVISION` and `MODEL_SHA256`.

ONNX I/O: input `image` `[8, 3, 256, 256]` float32 (static batch 8), output `logits` `[8, 3, 256, 256]`
(interior seeds, perimeter, contact dams; apply a sigmoid).

## Usage

```bash
uv sync
uv run filter-hot --split train --out outputs/scores_train.csv
```

The CSV has one row per tile: `project_id, tile_x, tile_y, iou, gt_frac, pred_frac`. The labels are rasterised on the tile
grid for the comparison; the dataset stores no masks. `--dataset` picks the version (see below).

Single image -> its buildings as GeoJSON (`inference/predict.py`): the v0.4.1-lr-wide model as ONNX, in overlapping 256 px chips,
then the Rust postprocessing (`hotpost`). A GeoTIFF is resampled to the model's zoom 19 resolution and gives lon/lat. A png/jpg
gives pixel coordinates, and is resampled only if `--gsd` (metres per pixel) is given:

```bash
uv run predict-hot image.tif                                  # -> image.geojson, each building with its score
uv run predict-hot photo.jpg --gsd 0.1                        # --gsd: metres per pixel
```

The model is `map-inspector/public/models/model_fp32.onnx`, which `scripts/export_web_onnx.py v0.4.1-lr-wide
map-inspector/public/models` writes. The command says how to make it when it is missing.

## Python: image -> maps -> buildings

```python
import numpy as np, rasterio
from PIL import Image
from inference.model import load_session, predict_image_maps
from inference.postprocess import building_mask, instance_map, instance_polygons

session = load_session()
rgb = np.asarray(Image.open("tile.png").convert("RGB"))
interior, boundary, contact = predict_image_maps(session, rgb)   # [H, W] probabilities each
instances = instance_map(interior, boundary, contact)            # per-building instance ids, 0 = background
mask = building_mask(interior, boundary, contact)                # the same as one mask
transform = rasterio.transform.from_bounds(west, south, east, north, rgb.shape[1], rgb.shape[0])
polys = instance_polygons(instances, transform)                  # one polygon per building, in the CRS of the transform
```

## Pipeline (`src/pipeline`)

Runs a list of steps over every tile in a split. Each step lives in its own file in `src/pipeline/steps/`
and has the signature

```python
def my_step(image: np.ndarray, buildings: list[Building], meta: TileMeta) -> StepResult:  # StepResult(buildings, confidence, drop)
```

`image` is HWC uint8 RGB, `buildings` are the tile's labels as returned by the previous step (a `Building` is an
`osm_id` and a shapely outline in lon/lat), and `meta` has the tile key (`meta.key`), its bounds and
`meta.transform`, which maps pixels to lon/lat. Steps run in the order of `default_steps` in `src/pipeline/run.py`; a tile is
dropped at the first step that returns `drop=True`.

## Dataset layout (`src/pipeline/layout.py`)

The pipeline reads, and writes, a dataset version in one layout. Versions are numbered v0.0, v0.1, v0.2, ... and each is
a tag of `LundAISociety/hot-building-segmentation`; v0.0 is the original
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
uv run run-pipeline --dataset build/v0 --split train --sample 100 --out outputs/try   # a quick trial on 100 tiles
uv run run-pipeline --dataset build/v0 --out outputs/v0.2                             # every split: the next version
```

The output folder is itself a dataset version: `manifest.json`, `README.md` and `tiles/<split>-<n>.parquet` with only the
kept tiles, numbered one above the one that was read. Images are copied as stored, tiles the steps did not change keep
their stored pieces exactly, and changed labels are cut to their tile again. `results.csv` has one row per tile that was
run with `dropped`, `dropped_by`, each step's confidence and its `info` dict as JSON; the dropped tiles are the ones
missing from the version. A run that was interrupted resumes where it stopped when started again with the same `--out`.
Upload it with

```bash
uv run hf auth login                                      # once, with a write token
uv run python scripts/upload_hf.py outputs/v0.2 "Cleaned labels via pipeline"
```

This replaces the files of `main` of `LundAISociety/hot-building-segmentation` (`DATASET_REPO`) with the version and tags the
commit `v<version>`; earlier commits stay in the repo's history, and an existing tag is only moved with `--replace-tag`.
Set `DATASET_REVISION` in `src/inference/model.py` to the tag, or to the commit it printed, to make the pipeline read it.

Tiles are processed in chunks of `--batch` (default 64), the next chunk being read while the steps run on the current one.

No model runs in the pipeline. Steps that need to know what a model sees read it from a prediction set of
[LundAISociety/hot-building-predictions](https://huggingface.co/datasets/LundAISociety/hot-building-predictions) through
`pipeline.predictions.PredictionSet`: only the set's `polygons.parquet` is downloaded (74 MB for the default), the buildings of a tile
are looked up by its key and rasterised on the tile's grid. `--predictions <id>` picks the set (default `unet-efficientnet`, the U-Net
EfficientNet's; `asymmetric-loss` is the output of the model pinned in `inference.model`; `REVISION` in `pipeline/predictions.py` pins the repo). A tile that the set does not cover is an
error: make predictions for the dataset version first (`make-predictions`). A step that needs predictions is a class that takes the
`PredictionSet` (see `AlignShift`) and is added in `default_steps` in `src/pipeline/run.py`.

### Steps

In order:

- `mexico_hurricane_filter`: drops every tile of the Mexico hurricane projects (the 18 "MEXICO ACAPULCO RECOVERY FROM HURRICANE
  OTIS" projects, 2,331 tiles of v0.0) and of projects 22810 and 16871 (8 and 51 tiles). It picks tiles by project, so it runs first. The
  validation split is copied without any step, so its tiles of these projects stay.
- `nested`: removes small labels that lie inside a larger one (slivers, stray clicks).
- `align_shift`: measures the whole-pixel translation (within ±6 m) of a tile's labels that maximises IoU against the
  predicted buildings, if it gains at least 0.02 IoU. It only measures.
- `realign`, then `refine`: when every tile is done, `pipeline.realign` moves the labels. A tile gets the weighted
  median of the shifts measured around it and each building moves with the tile holding most of it, so buildings that
  cross a tile border stay whole. `pipeline.refine` then corrects single tiles and buildings where an ensemble of
  models (`ENSEMBLE` in `refine.py`) agrees that the shift is wrong. `realign.csv` lists the shifts applied.
- `nodata`: cuts labels off the black padding at the edge of the imagery. It is a final step (`pipeline/final.py`) and
  always runs last.

```bash
uv run run-pipeline --dataset build/v0 --out build/v0.2    # v0.2 is built from v0.0, never from a later version
```

## Training and predictions

```bash
uv run train-hot LundAISociety/hot-building-segmentation --revision v0.2 --seed 0
uv run --with torch --with transformers make-predictions by-dataset --weights <decoder.pt> \
    --id <id> --label "<name>" --trained-on v0.2
uv run score-predictions outputs/predictions/* --labels v0.2
```

The decoder predicts the interior, the perimeter and, for every building pixel, the unit vector towards the building's
centre. `inference/postprocess_vector.py` follows the vectors to split buildings, as in Cellpose; `--threshold
footprint_interior=0.38` changes its settings. `--watershed-version` (default `vector`) picks the decoder. The v0.0 and v0.1 models predict contact dams instead
and run with `--watershed-version contact` (`inference/postprocess.py`). Models and predictions are on the hub: [models](https://huggingface.co/LundAISociety/dinov3-building-segmenter-by-dataset),
[predictions and scores](https://huggingface.co/datasets/LundAISociety/hot-building-predictions).

### The training run (`src/training`)

`train-hot` rents a RunPod GPU pod (`--local` runs on this machine), ships the worker and always deletes the pod; `--reap` deletes
leftovers. The worker is the package `hot_worker/`, started by `train_worker.py`: `config`, `targets` (a tile's labels to the
four target maps), `data` and `windows` (what the model is shown), `augment`, `model`, `loss`, `metrics` and `validate` (pixel
metrics, panoptic quality, the sweep of the watershed settings), `checkpoint`, `trainer` and `cli`. Its flags are the fields of
`hot_worker.config.Config`; the launcher refuses a flag the worker does not know before it rents anything.

**What the model is shown.** A training image is a window on the map around a tile, drawn at random: moved by up to a quarter
of a tile (`--shift`), from a crop to 1.5 tiles wide (`--min-side`, `--max-side`), turned by any angle (`--max-angle`, 180 turns it
all the way round) and mirrored half of the time (`--mirror`). On the GPU the colours change as well: some images get the colour and light of another image of the batch (a Fourier style
swap of the lowest frequencies, so the buildings stay where they are), some a colour grading from a set of looks (warm, cool, hazy,
vivid, arid, lush, low sun, overcast; `--luts <folder>` adds any `.cube` files), then jitter and noise. It is made in one step from the tiles of the same project and split that
it overlaps, and its targets from their labels, with the pieces that the tile borders cut put together; no outline is drawn
where the labels end, and the loss ignores pixels outside the tiles. Validation uses whole tiles. `--context <folder or repo>`
gives a share (`--sharp-share`, 0.5) of the samples sharper images of the tiles:

```bash
uv run build-context --dataset outputs/v0.2-filtered --out outputs/context                                  # z20 imagery of the drone projects' train tiles
uv run build-context --dataset outputs/v0.2-filtered --splits validation test --out outputs/context-rest   # and of the other splits
uv run train-hot LundAISociety/hot-building-segmentation --revision v0.2 --context outputs/context,outputs/context-rest   # --local only: a pod cannot read these folders
```

For a pod the sharper images are on the hub, in the private dataset `LundAISociety/hot-building-segmentation-highres` (the same
files as the two folders): `--context LundAISociety/hot-building-segmentation-highres`.

To look at what a batch holds, `uv run viewer-augment outputs/v0.2-filtered --context outputs/context,outputs/context-rest` opens a page with
random tiles, each as stored, from the sharper imagery and as several random windows, with the targets drawn over every image
(hold `h` to hide them, `c` to see a window before the colour changes that the GPU makes, and the caption says whose colours or which look it got).

**What it trains on.** All of it: `--train-split` is `train+validation+test`, so no tile is held out, and the validation loss and
metrics that are logged are those of tiles it trains on (`--val-split` still picks them). A window may cross from one split into
another. Which projects count for less is in `src/training/project_weights.json`: the loss of a sample, all three outputs, is
multiplied by the weight of its project (Myanmar 18618, 18604 and 29112 by 1/4, 16698, 34854 and 29081 by 1/3, 18571, 16722
and 29145 by 1/5), and a project that is not named counts in full. The launcher ships the file and passes `--project-weights`.
The Mexico hurricane projects and projects 22810 and 16871 are left out of the dataset by the pipeline (`mexico_hurricane_filter`).

## Viewer (`src/viewer`)

A way to get a human's verdict on a change to the labels, e.g. from Claude after it changed a cleaning step. Give it the
version before and after the change; it opens a page with the tiles where they differ most, or the ones you list, and
waits until the reviewer presses Finish.

```bash
uv run viewer v0.0 outputs/align_shift_local                    # the 30 most different tiles (--top N)
uv run viewer outputs/nested_before outputs/nested_try --tiles keys.txt --question "Are the removed labels really inside another?"
```

A version is a folder written by `run-pipeline`, a dataset tag (`v0.0`) or `hub:<repo>@<revision>`. `--tiles` is a file
(or `-` for stdin) with one `<project_id>/<tile_x>/<tile_y>` per line, optionally followed by a note shown with the tile.
Without it, tiles are ranked by label IoU between the versions (a tile in only one counts as 0), then by the change in
building count.

Each tile shows the two labellings side by side, in random order so the reviewer doesn't know which is the change,
plus both overlaid. Keys: `1` / `a` / `←` left, `2` / `d` / `→` right, `3` / `w` / `↑` / `↓` tie / can't tell, `0` clear, `c` comment, `j`/`k` move, hold `h`
to hide the labels, `f` toggles the fill.

The answers are written after each one to `outputs/reviews/<time>.json` (or `--out`), translated back to `a` / `b` / `tie`,
with each tile's IoU, building counts and comment. On Finish (or Ctrl-C) the process prints the file's path, the counts and
every answered or commented tile, then exits. An agent should run it in the background and read that output when it ends.

## Map inspector: in-browser inference (`map-inspector`, Inference mode)

The map inspector's Explore view has an **Inference** mode (`#m=inference` in the URL). It runs the by-dataset model (frozen DINOv3
ViT-S/16 + decoder) and the postprocessing in the browser, on the z19 tiles in view. The tiles can be any OAM imagery: the selected
project's, an image from the OAM catalogue in view, or a pasted OAM id, GeoTIFF URL or `{z}/{x}/{y}` URL. Model and postprocessing
run in Web Workers. Results are in `map-inspector/INFERENCE_REPORT.md`.

The ONNX models are not committed. Export them into the git-ignored `map-inspector/public/models/` (or copy existing
`model_<variant>.onnx` files there). Variants that are missing are disabled in the UI:

```bash
uv run --with onnx --with onnxscript --with onnxconverter-common python scripts/export_web_onnx.py v0.4.1-lr-wide map-inspector/public/models
# -> model_fp32.onnx (98.5 MB), model_fp16.onnx (49.5), model_int8.onnx (35.0), model_int8conv.onnx (25.4)
```

Run it (`vite dev` and `vite preview` send `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: credentialless`; the page has to be cross-origin isolated for WASM threads):

```bash
cd map-inspector && pnpm install && pnpm dev     # http://localhost:5173/#m=inference , then zoom to 17+ over imagery
```

`pnpm build` leaves the models out of `dist/` and copies onnxruntime-web's files into `dist/ort/`. A deployed copy sets
`VITE_INFERENCE_MODELS` to wherever the models are served, and its host must send the two headers above.

The Rust/wasm postprocessing (`rust/` at the repo root, crate `hotpost`) is committed prebuilt in `rust/pkg/` (552 KB of wasm, 208 KB
gzipped). To rebuild it you need Rust with the `wasm32-unknown-unknown` target and wasm-pack:

```bash
cd rust && wasm-pack build --release --target web --out-dir pkg -- --features wasm && rm -f pkg/.gitignore
```

`rust/RESULTS.md` has the parity checks against the Python. `map-inspector/bench/` holds the benchmark harness: `reference.py`
(server side, VHR benchmark chips), `run.mjs` (browser runs in Playwright) and `e2e.mjs`, which drives the Inference mode of a
running `pnpm dev` and writes screenshots and timings to `outputs/web_inference/`:

```bash
cd map-inspector && ANYWHERE=27.7106,85.2993 node bench/e2e.mjs http://localhost:5173 --pyodide --wasm
```

## Golden validation set (`src/golden`, `create-golden-set`)

The labels are too noisy to measure a model against, so the validation split is replaced by tiles whose labels a human
has corrected one by one.

```bash
uv run golden-set sample                     # the queue: the train/validation tiles of v0.3 with drone imagery, in the order they are picked
uv run golden-set bake --tiles 400 --n 200   # the first 400 tiles of the queue on the hub for the editor; 200 to accept
uv run golden-set pull                       # the reviews committed from the editor, as labels/*.geojson
uv run golden-set export --version 0.4       # outputs/v0.4: the accepted tiles as validation, the rest of train+validation as train
```

**The queue** (`outputs/golden_set_drone/queue.jsonl`) is fixed once written, and the set of size n is its first n tiles (rejected
ones skipped), so 200 tiles include the first 100. Tiles are described by what unet-efficientnet sees on them, not by the
labels: each falls into a stratum of building count (empty / few / many), size (small / large), layout (sparse / dense) and
shape (regular / irregular), split at the medians. The order shares any prefix out between the projects in proportion to
their tile count, and within a project between its strata in proportion to the square root of theirs, so even a project's
first few tiles are of different kinds (the Sainte-Laguë sequence at both levels; `--project-power`, `--stratum-power`).
Ties and the order within a stratum come from a hash of `--seed` and the tile key, so the queue is the same on every
machine. Test is never touched.

**The editor** is a React app in `create-golden-set`, hosted as a static Hugging Face Space. `bake` writes what it shows
of each tile (labels, the model's buildings, images, probabilities) to a private dataset repo; reviewers sign in with
Hugging Face, take a batch of 10 tiles and commit their reviews of it together (`golden.hub` has the repo's layout).
`pnpm dev` runs it locally and asks for an HF token; `create-golden-set/README.md` has how to run and deploy it and where its data is. It shows the tile with its neighbours dimmed around it, the labels
joined with their pieces on the neighbouring tiles (so a building on the border moves as a whole), and the model's
buildings dashed. A label is coloured by the model's mean building probability over its pixels: red (< 0.25) with × to
remove it, green (≥ 0.6) with ✓ to keep it and ✎ to modify it, amber in between. Labels move, resize and rotate with a
transform box, their points are edited after a double-click, and new ones are drawn as polygons or rectangles, or added
from a building the model sees that has no label (+). *Auto-shift all* moves every label by the translation `align_shift`
would measure; *fit* moves one label onto the model's building it lies on most. `pull` writes each
reviewed tile to `outputs/golden_set_drone/labels/<project>_<x>_<y>.geojson` (lon/lat, cut to the tile) and logs it to
`reviews.jsonl`.
