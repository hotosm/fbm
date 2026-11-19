# Dataset HOT

Cleans label errors in the HOT VHR building dataset, trains one fixed model on every dataset version, and compares them. `README.md` has the overview.

## Markdown files

- Only update a markdown file on your own initiative (README, model cards, docs).
- If a markdown file is getting outdated because of a change, tell the user explicitly which file and what is stale. Do not fix it beforehand.

## Code

- Write type-safe code. No `Any`, no `cast`. Checked with pyright in strict mode (`uv run pyright`).
- If a library has untyped functions, add the types as stubs under `typings/`, never in the file that uses the library.
- Do not add flags for properties. Hardcode them as constants instead (training hyperparameters live in `recipe.py`).
- Follow the ruff rules (`uv run ruff check`, `uv run ruff format`) and write code that is easy to maintain and extend.
- Keep training and model code simple.
- Be aware of Claude's limitations in regards to understanding the dataset and its inspection. A change might lead to improved metrics but problems that are obvious to a human inspecting the changes.

## Hugging Face

- Keep the READMEs and model cards that are pushed to Hugging Face short and to the point.
- Nothing goes to the hub without the user's permission. A real `train-model` run is the exception the user gives by starting it: at its end it writes the model folder to `hot-models`, the strided predictions
  to `hot-building-predictions` (with their manifest entry), and the scores to `hot-metrics`. Check that the token may write to all three before billing anything (the launcher does).
- The repos: `LundAISociety/hot-building-segmentation` (datasets, one tag per version), `hot-models` (one folder per model: `decoder.pt`, `config.json`, `loss_history.json`, `perf.jsonl`,
  `metrics.json`, `postprocess.json`, `run.json`, `model.json`, optionally `encoder.pt` and `onnx/`), `hot-building-predictions` (`predictions/<model>/{channels,polygons}.parquet`, `manifest.json`),
  `hot-metrics` (`schema.json`, `benchmarks/<dataset version>/`, `models/<model>/{tile_scores,results}/`). Published ids are never overwritten.

## Training and predictions

- Training is done through runpod: about 70 min of training for 15 epochs, then about 1.5 h for the sweeps, the predictions and the scores (about $1.5 on a secure 3090). Community pods are tried first, then the secure cloud, with a 4090, 3090, A40 or A6000 (`training/const.py`). The launcher refuses a working tree with changes (the model records the commit), and needs `--revision`, `--name` and `--description`.
- Do not train on your own initiative, but offer to monitor the training run and periodically report the metrics to the user.
- Fine-tuning is a separate benchmark (`src/finetune`, described in `finetuning.md`). Its 450-label pool leaves the remaining project tiles for evaluation; only the final output head is trained, with L2 regularization toward the published head. Validation checks include steps 0, 1, 2, 5, 10 and every 25 steps; at the full 450-label budget there is no validation and the last step is kept.
- `finetune-on-pod` runs the benchmark on RunPod with an 8-hour and $10 limit, collects snapshots locally, and does not publish to the Hub. A new launch does not import previous local results. The pod workflow has not yet been tested end to end.
- The best epoch is the one with the lowest loss on the validation split, and a run stops after `recipe.PATIENCE` epochs without a new lowest. The test split is scored once, at the end.
- After the training the pod sweeps the watershed settings on the strided maps, predicts every tile of the dataset version strided, scores it on all of its tiles, and uploads the predictions.
- Predictions are strided (`predictions.strided`): windows 170 px apart, blended into the tiles, stored per tile. The polygons are made from the stored channels (4 bit, 256 px) only, so
  `predictions.repolygon` makes the same polygons from a channels file.
- Scores are counts per tile (`predictions.score`, inner part of the tile only); the metrics, their weights (the square root of the labels of a project) and the intervals come from the counts. A result has a slice for all tiles, each split, and `split=held-out` (validation and test); the interval is that of the difference to the baseline v1.0-a, added to its score, so the baseline has to be scored on a benchmark first.
- Models that are already in the model repo are put on a new dataset version with `ship-predictions` (a queue on this machine) or `ship-on-pod` (the same on a rented pod): strided predictions, scores and manifest entry for each, skipping what the manifest has.
- Always evaluate with the tuned watershed settings of each model (`--threshold name=value`), never the defaults: those of the older models are the `settings_used` of their `postprocess.json` in the model repo, those of a new run its strided sweep (`panoptic_tuned_strided` in `metrics.json`, `panoptic_tuned_weighted` when that did not run). Say which settings a score used.

## Naming

- Models are named after the dataset version, with a short suffix for the changes to the model.
- Ask the user for naming confirmation before uploading anything.

## Branches

- New dataset and model revisions are worked on in a separate branch (`vX.Y`).
- Refactoring and smaller performance improvements can go directly to `main`.

## Before merging

1. Compare the branch with `main` and check that every change is intended and scalable.
2. Flag code that looks like temporary files and is not unused.
3. Run all the checks, and report any failure with its output:
   - `uv run pytest`
   - `uv run ruff check` and `uv run ruff format --check`
   - `uv run --with vulture vulture`
   - `uv run pyright`
4. Rebase onto `main`, carefully.
5. Surface every uncertainty to the user, and let them decide how a merge problem is handled. Do not resolve conflicts on your own judgment.

## Commands

New dataset version `vX.Y` end to end. Steps 2 and 3 upload to the hub: ask first.

```bash
# 1. generate the dataset from build/v1.0 (download it from Hugging Face first)
uv run generate-dataset --version X.Y   # writes build/vX.Y

# 2. upload it: one commit on main + tag vX.Y (--replace-tag moves an existing tag)
uv run upload-dataset build/vX.Y "vX.Y: <what changed>"

# 3. train on RunPod: the model, the strided predictions and the scores come back and are uploaded (outputs/runpod/<run>/)
uv run train-model LundAISociety/hot-building-segmentation --revision vX.Y --name vX.Y --description "<what it is>"   # --dry-run prints the plan and rents nothing

# 4. by hand, not part of train-model (which does this on the pod): models that were not trained by it, a new dataset version or other settings, rescoring a set (`score-predictions`): the benchmark is a folder of a clone of hot-metrics (benchmarks/<dataset version>)
uv run --with torch --with transformers generate-predictions \
    --weights hub:LundAISociety/hot-models/<name>/decoder.pt \
    --dataset hub:LundAISociety/hot-building-segmentation@vX.Y \
    --benchmark <clone of hot-metrics>/benchmarks/vX.Y \
    --id <name> --label "<name>" --trained-on vX.Y   # scoring needs a clean git tree: the results name the commit

# 5. fine-tuning benchmark, local: fine-tune the output head on N labels per test project, score the eval tiles; N = 0 is run automatically
uv run finetune-benchmark --weights hub:LundAISociety/hot-models/<name>/decoder.pt \
    --dataset hub:LundAISociety/hot-building-segmentation@vX.Y --polygons 50 100 200 300 450   # clean git tree, as for scoring

# 6. the same benchmark on RunPod (outputs/finetune-runpod/<run>/benchmark/); add --dry-run to print the plan without renting
uv run finetune-on-pod --weights hub:LundAISociety/hot-models/<name>/decoder.pt \
    --dataset hub:LundAISociety/hot-building-segmentation@vX.Y --polygons 50 100 200 300 450
```
