# Fine-tuning benchmark

How much a published model gains from a few labels of a project it has never seen. `finetune-benchmark` (`src/finetune/`, recipe in `src/finetune/recipe.py`):

- Each project of the test split is cut into a pool of at least 200 labels, grown from a seed tile, and the eval part, the rest of the project. The eval part is the same for every N.
- For each N, the decoder is fine-tuned on the shortest start of the pool with N labels (encoder frozen, at most 300 steps, AdamW, warmup over 25 steps to 3e-5, then cosine to 1e-6).
  The step is chosen by the loss on the rest of the pool, step 0 (the published decoder) included. N = 200 uses the whole pool, so it has no validation and keeps step 300.
- The eval tiles are predicted strided and scored as in `predictions.score`. N = 0 is the published model without a fine-tune, the baseline.

## v1.1 (2026-11-12)

Decoder `hot-models/v1.1`, dataset `v1.1`, watershed settings of v1.1 (its `postprocess.json`) for every N. PQ, with the 80% interval of the difference to N = 0 (1000 resamples):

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
