# dataset-hot

This repo is for filtering the [hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation)
dataset with different methods, finding and cleaning up label errors to increase the quality of the training data.

## Pins

| What | Pin |
| --- | --- |
| Dataset | `LundAISociety/hot-building-segmentation` (`DATASET_REPO`, `DATASET_REVISION` in `src/pipeline/layout.py`) |
| Models | `LundAISociety/dinov3-building-segmenter-by-dataset`, one folder per model (`v0.4.1-lr-wide/`, ...) |
| Backbone | `facebook/dinov3-vits16-pretrain-lvd1689m` (gated: the HF token must have accepted its licence) |
| Post-processing | the vector watershed in Rust (`rust/`, the `hotpost` module); `src/inference/postprocess_vector.py` is its Python reference, which the training pod runs |

## predict-hot (`src/inference/predict.py`)

Single image -> its buildings as GeoJSON: the v0.4.1-lr-wide model as ONNX, in overlapping 256 px chips,
then the Rust postprocessing (`hotpost`). A GeoTIFF is resampled to the model's zoom 19 resolution and gives lon/lat. A png/jpg
gives pixel coordinates, and is resampled only if `--gsd` (metres per pixel) is given:

```bash
uv sync
uv run predict-hot image.tif                                  # -> image.geojson, each building with its score
uv run predict-hot photo.jpg --gsd 0.1                        # --gsd: metres per pixel
```

The model is `map-inspector/public/models/model_fp32.onnx`, which `scripts/export_web_onnx.py v0.4.1-lr-wide
map-inspector/public/models` writes. The command says how to make it when it is missing.

## Pipeline (`src/pipeline`)

`run-pipeline` reads a dataset version and writes the next one with the labels of a few projects moved onto their imagery, each by its
own constant shift (`SHIFTS` in `src/pipeline/steps/global_shift.py`): 15857 (4.5 px north), 22842 (2 px north) and 17288
(3 px east). Nothing else changes: the other tiles are copied as they are. The earlier steps (Mexico hurricane filter, nested,
align_shift with realign and refine, missing, nodata) are gone; v1.0 has their result, and `git log` has the code.

Each shift is the one with the best pooled IoU between the project's labels and four models' buildings, searched over both axes at
once (`python -m pipeline.steps.global_shift build/v1.0 [project]` measures it). The module lists, per project, the IoU gain and
how many tiles agree; 17291, the weakest, is left out. Labels are stored cut to their tile, so the step joins the pieces of a building by
`osm_id`, moves the whole building and cuts it to the tiles again; a shift per tile would tear buildings at the tile borders.

```bash
uv run run-pipeline --dataset build/v1.0 --out build/v1.1 --version 1.1
```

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
`is_clipped`. There is no mask column: the labels are the truth, and a mask is the labels rasterised on the tile grid (`pipeline.dataset.rasterise`).

The output folder of `run-pipeline` is itself a dataset version: `manifest.json`, `README.md`, `tiles/<split>-<n>.parquet` (the files of the
version that was read, those without a tile of the project copied byte for byte) and `ignore.parquet` if there was one, numbered
`--version` or one above the one that was read.
Upload it with

```bash
uv run hf auth login                                      # once, with a write token
uv run python scripts/upload_hf.py outputs/v0.2 "Cleaned labels via pipeline"
```

This replaces the files of `main` of `LundAISociety/hot-building-segmentation` (`DATASET_REPO`) with the version and tags the
commit `v<version>`; earlier commits stay in the repo's history, and an existing tag is only moved with `--replace-tag`.
Set `DATASET_REVISION` in `src/pipeline/layout.py` to the tag, or to the commit it printed, to make the pipeline read it.

No model runs in the pipeline. Measuring a shift needs to know what a model sees: that is read from a prediction set of
[LundAISociety/hot-building-predictions](https://huggingface.co/datasets/LundAISociety/hot-building-predictions) through
`pipeline.predictions.PredictionSet`: only the set's `polygons.parquet` is downloaded (74 MB for the default), the buildings of a tile
are looked up by its key and rasterised on the tile's grid. A tile that the set does not cover is an
error: make predictions for the dataset version first (`make-predictions`).

## Training and predictions

```bash
uv run train-hot LundAISociety/hot-building-segmentation --revision v0.2 --seed 0
uv run --with torch --with transformers make-predictions by-dataset --weights <decoder.pt> \
    --id <id> --label "<name>" --trained-on v0.2
uv run score-predictions outputs/predictions/* --labels v0.2
```

The decoder predicts the interior, the perimeter and, for every building pixel, the unit vector towards the building's
centre. `inference/postprocess_vector.py` follows the vectors to split buildings, as in Cellpose; `--threshold
footprint_interior=0.38` changes its settings; `make-predictions` runs it in Rust (`rust/src/instances.rs`). The v0.0 and v0.1 models,
which predict contact dams instead, can no longer be run. Models and predictions are on the hub: [models](https://huggingface.co/LundAISociety/dinov3-building-segmenter-by-dataset),
[predictions and scores](https://huggingface.co/datasets/LundAISociety/hot-building-predictions).

### The training run (`src/training`)

`train-hot` rents a RunPod GPU pod (its GPUs, cloud, budget and limits are in `src/training/const.py`), ships the worker and always deletes the pod; `--reap` deletes
leftovers. The worker is the package `hot_worker/`, started by `train_worker.py`: `config`, `targets` (a tile's labels to the
four target maps), `data` and `windows` (what the model is shown), `augment`, `model`, `loss`, `metrics` and `validate` (pixel
metrics, panoptic quality, the sweep of the watershed settings), `checkpoint`, `trainer` and `cli`; the numbers that are not flags are in `recipe`. Its flags are the fields of
`hot_worker.config.Config`; the launcher refuses a flag the worker does not know before it rents anything.

**What the model is shown.** A training image is a window on the map around a tile, drawn at random: moved by up to a quarter
of a tile (`--shift`), from a crop to 1.5 tiles wide (`--min-side`, `--max-side`), turned by any angle (`--max-angle`, 180 turns it
all the way round) and mirrored half of the time (`--mirror`). On the GPU the colours change as well: some images get the colour and light of another image of the batch (a Fourier style
swap of the lowest frequencies, so the buildings stay where they are), some a colour grading from a set of looks (warm, cool, hazy,
vivid, arid, lush, low sun, overcast), then jitter and noise. It is made in one step from the tiles of the same project and split that
it overlaps, and its targets from their labels, with the pieces that the tile borders cut put together; no outline is drawn
where the labels end, and the loss ignores pixels outside the tiles. Validation uses whole tiles. `--context <folder or repo>`
gives a share (`--sharp-share`, 0.5) of the samples sharper images of the tiles:

```bash
uv run build-context --dataset outputs/v0.2-filtered --out outputs/context                                  # z20 imagery of the drone projects' train tiles
uv run build-context --dataset outputs/v0.2-filtered --splits validation test --out outputs/context-rest   # and of the other splits
uv run train-hot LundAISociety/hot-building-segmentation --revision v0.2 --context outputs/context,outputs/context-rest   # a pod cannot read local folders: put them in a hub repo and pass that
```

For a pod the sharper images are on the hub, in the private dataset `LundAISociety/hot-building-segmentation-highres` (the same
files as the two folders): `--context LundAISociety/hot-building-segmentation-highres`.

**What it trains on.** All of it: `--train-split` is `train+validation+test`, so no tile is held out, and the validation loss and
metrics that are logged are those of tiles it trains on (`--val-split` still picks them). A window may cross from one split into
another. Which projects count for less is the `weight` of each project in the dataset's `manifest.json`: the loss of a sample, all three
outputs, is multiplied by the weight of its project (in v1.0 Myanmar 18618, 18604 and Peru 29112 by 1/4, Peru 16698, Cuba 34854 and Peru 29081 by 1/3,
Myanmar 18571 and Peru 16722 by 1/5; every other project has weight 1). A version before v1.0 has no weights, and training on it
counts every project in full and says so. The weights are set when the version is built (`WEIGHTS` in `scripts/make_v1.py`), and a later version
inherits them; changing one is an edit of the manifest, no tile file changes.
The Mexico hurricane projects, projects 22810 and 16871 (and, from v1.0, 29145) are not in the dataset: v1.0 was built without them.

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

`rust/RESULTS.md` has the parity checks against the Python.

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
