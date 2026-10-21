# Changelog

## Unreleased: branch `feat/wide-hidden`

- Training flags `--decoder-hidden` (the trunk's channels, default 128 as in every published model), `--decoder-fine` (default 2, the wide
  decoder) and `--weight-decay` (AdamW, default 1e-4 as before). The defaults train the same network as before.
- `Decoder.from_state` rebuilds a decoder of any width from its weights; `make-predictions by-dataset` and `export_web_onnx.py` use it, so
  they load a wider trunk. The hub repo's own `model.py` still assumes a trunk of 128.
- `train-hot`'s slow-pod check knows the recipe: a healthy pod's samples/s is the median of earlier runs with the same GPU, encoder, decoder,
  image size and batch (`outputs/runpod/*/out/perf.jsonl`), else the 2026-10-12 table, which only holds for the narrow decoder; no check
  when neither applies. `--slow-frac` (default 0.4, 0 = off) sets the share. The table had replaced healthy pods training the wide trunk.

## Cleanup: branch `cleanup`

- Removed the ONNX v1 path (`filter-hot`, `src/inference/{model,filter,postprocess}.py`, `scripts/export_onnx.py`), `scripts/regular_report.py`,
  the prediction models `asymmetric` and `hotv5`, the contact watershed (`watersheds.py`), `_dinov3.py`, and the pipeline's cell steps (`cells.py`).
- `make-predictions by-dataset` always uses the vector watershed in Rust (`--watershed-version` is gone) and the network of `training.hot_worker.model`.
- `run-pipeline` cleans the validation split by default; `--keep-validation` copies it unchanged (replaces `--clean-validation`).
- Single definitions: `DATASET_REPO`/`DATASET_REVISION` in `pipeline/layout.py`, `SIZE` in `pipeline/tile.py`, `Key` in `pipeline/base.py`.
- `hot_worker/preprocess.py` makes a training sample (image, the 4 target maps, the valid mask) and replaces `targets.py` and the
  sample code of `windows.py`/`data.py`: the same outputs on 300 real windows, 39.6 → 22.7 ms per sample on a Mac core. It stays Python;
  a Rust port was tried and dropped, the Rust (`hotpost`) is for the postprocessing only.

## Unreleased: branch `feat/ignore-and-tta`

Made from `main` (c0691a7). Not yet run on the full dataset.

### Added

- **Pipeline step `missing`** (`src/pipeline/steps/missing.py`): marks the buildings a model sees but the labels lack, so
  that training does not learn to erase them. A predicted building counts as missing when its score is at least
  `MIN_SCORE` (0.6), its area is at least `MIN_M2` (4 m²) and labels cover at most `MAX_COVERED` (10%) of it. It is
  widened by `BUFFER_PX` (2 px) and cut to the tile. The step never changes labels or drops tiles. It is a final step:
  `missing` → `nodata`.
- **`ignore.parquet`** in a pipeline output folder, next to the manifest: one row per tile that has ignore areas, with
  `project_id`, `tile_x`, `tile_y` and `ignore` (WKB polygons, lon/lat). `pipeline.final` writes it from the new
  `StepResult.ignore` field. The tile files and their schema are unchanged. The dataset card describes the file when it
  is there.
- **Training flag `--ignore`** (`hot_worker.config`): reads the dataset's `ignore.parquet` and marks those pixels as not
  valid in each training window, so the loss leaves them out, as it already does for pixels outside the tiles. The
  training log says how many training tiles have ignore areas. Off by default.
- **Prediction flag `make-predictions --tta {1,2,4,8}`** (`src/predictions/tta.py`): averages the model's maps over
  mirrored and turned copies of each tile (2: a mirror, 4: the quarter turns, 8: all of them) before the buildings are
  found. Vector maps are turned with the image. The copies used are recorded as `tta` in the metadata of
  `channels.parquet` and `polygons.parquet`. Model time grows by the number of copies. Default 2 (the tile and its mirror); `--tta 1` is the old single pass, the
  behaviour before.
- **Training flags `--schedule {constant,cosine}`, `--warmup-steps` (500), `--min-lr` (1e-5)**
  (`hot_worker/schedule.py`, branch `feat/lr-schedule`): with `cosine`, the learning rate rises linearly from 1% of
  `--lr` to `--lr` over the warmup steps, then falls on a cosine to `--min-lr` at the last optimizer step of the last
  epoch. It is set before every optimizer step. The step count is saved in `resume.pt`, so a run that goes on on
  another pod goes on at the same point; an older `resume.pt` goes on at epochs × steps per epoch. The epoch log line,
  `perf.jsonl` and `loss_history.json` (`lr`) record the rate. Default `constant`, as before.
- **Training flag `--decoder-width {normal,wide}`** (temporary, branch `feat/lr-schedule`; removed by the cleanup, which always trains the wide decoder): `wide` doubles the channels
  of the decoder's stages at 1/4, 1/2 and full size (2.25M → 2.93M parameters), keeping the part names.
  `make-predictions by-dataset` reads the width from the checkpoint, so wide weights load without a flag.
- `PredictionSet.scored(key)`: the predicted buildings of a tile with their scores.
- `PredictionModel.vector_work` / `tta`, and `Watershed.vectors`, which the by-dataset vector models set to the vector
  maps' positions.
- Tests: `tests/test_missing_step.py`, `tests/test_tta.py`, and an ignore-mask test in `tests/test_worker_data.py`.

### Changed

- `default_final_steps` now takes the prediction set: `[Missing(predictions), nodata]`.
- `scripts/upload_hf.py` uploads `ignore.parquet` when the folder has one (before, the upload would have deleted it from
  the hub as a stale file).

### Not done

- `predict-hot` (ONNX) has no test-time augmentation; only `make-predictions` has it. (The older ONNX path, `src/inference/model.py`, was removed by the cleanup.)
- `MIN_SCORE` and `MAX_COVERED` are first guesses. Check the `missing` info in `final.csv` (`missing`, `ignore_share`)
  after a run.
- The postprocessing thresholds were tuned on single-pass maps and may need tuning again for averaged ones.
