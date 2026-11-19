# Fine-tuning benchmark

How much a published model gains from a few labels of a project it has never seen. `finetune-benchmark` (`src/finetune/`, recipe in `src/finetune/recipe.py`):

- Each project of the test split is cut into a pool of at least 450 polygon pieces, grown from a seed tile, and an eval part consisting of the remaining tiles. The eval part is the same for every N. A project must have enough labels for the pool and at least one tile left for evaluation. Whole tiles are selected, so the number of labels used may exceed N.
- For each N, only the decoder's final output head (weights and bias) is fine-tuned on the shortest start of the pool with N labels. The encoder and the rest of the decoder stay frozen. Training uses at most 300 steps, batch size 8, AdamW with weight decay 1e-4, warmup over 25 steps to 3e-5, then cosine decay to 1e-6. The training loss includes 1e-4 times the sum of squared differences between the head parameters and their published values.
- The checkpoint is chosen by task loss on the rest of the pool, checked at steps 0, 1, 2, 5 and 10 and every 25 steps. The first lowest loss wins; training stops after four regular validations without an improvement. Validation labels are additional to the training budget. N = 450 uses the whole pool, leaving no validation, so the final step is kept.
- The eval tiles are predicted strided and scored as in `predictions.score`. N = 0 is the published model without a fine-tune, the baseline.
- The published watershed settings stay fixed after adaptation unless explicitly overridden. Validation loss is not a direct measure of polygon quality.

Run locally from a clean checkout with `uv run finetune-benchmark --weights hub:LundAISociety/hot-models/v1.1/decoder.pt --dataset hub:LundAISociety/hot-building-segmentation@v1.1 --polygons 50 100 200 300 450 --out outputs/finetune-head-l2-pool450`. Results are local under `<out>/<revision>/`: `projects/` contains the splits, `runs/` the decoders, losses and predictions, `models/` the tile scores, and `results/` the aggregate metrics. Existing scored projects and results are skipped on rerun. Use a fresh output folder when changing the pool or recipe.

For RunPod, use `uv run finetune-on-pod --weights hub:LundAISociety/hot-models/v1.1/decoder.pt --dataset hub:LundAISociety/hot-building-segmentation@v1.1 --polygons 50 100 200 300 450`. Add `--dry-run` to print the plan without renting a pod. The launcher requires a clean checkout and Hugging Face and RunPod credentials, has an 8-hour and $10 limit, and saves collected results under `outputs/finetune-runpod/<run>/benchmark/` (change the parent with `--out`). It snapshots completed project scores and can restore the latest collected snapshot if a pod is replaced during a launch. A new launch starts fresh; it does not import prior local results. Nothing is published to the Hub. The RunPod workflow has not yet been tested end to end.

## v1.1 (2026-11-12, previous recipe)

The earlier benchmark used a 200-label pool and fine-tuned the whole decoder; these results are not directly comparable with the current recipe or its evaluation tiles. Decoder `hot-models/v1.1`, dataset `v1.1`, watershed settings of v1.1 (its `postprocess.json`) for every N. PQ, with the 80% interval of the difference to N = 0 (1000 resamples):

| | N=0 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| **all** | **0.4907** | 0.4843 [0.467, 0.496] | 0.4642 [0.432, 0.488] | 0.4760 [0.448, 0.495] | 0.4707 [0.453, 0.484] |
| 49804 | 0.5953 | 0.5953 | 0.5953 | 0.5910 | 0.5922 |
| 50793 | 0.4645 | 0.4708 | 0.4583 | **0.4711** | 0.4577 |
| 63498 | 0.6158 | 0.6158 | 0.6158 | 0.6071 | 0.5987 |
| 63828 | **0.4662** | 0.4346 | 0.3897 | 0.4110 | 0.4192 |

- No N beats the model without a fine-tune.
- At every N, recall rises (0.58 → 0.62–0.63) and precision falls more (0.67 → 0.57–0.62). Project 63828 loses the most, although its validation loss still falls at step 300.
- 49804 and 63498 keep step 0 up to N = 100, so they score as N = 0 there.
- The watershed settings, the keep rule included, were tuned on the published decoder, not on the fine-tuned ones. The drop in precision may come from settings that no longer fit, rather than from the fine-tune itself.
