"""The training recipe: the numbers of a run that are not flags, with the values of the best model so far, v0.4.1-lr-wide.

Change one here to train with another. The worker reads them as `recipe.NAME` when it needs them (not copied into its own
names), so a test can set one. The published models do not depend on these: `Decoder.from_state` reads a model's widths from its
weights, and the run that made it recorded the rest in its config.json.
"""

# the decoder (model.Decoder)
DECODER_HIDDEN = 128  # channels of the trunk where the encoder's maps are fused: a multiple of 32 (GroupNorm's groups)
DECODER_FINE = 2  # multiplier of the channels at 1/4, 1/2 and full size: 1 (the narrow decoder of the models before v0.4-lr-wide), 2 or 4

# the targets (preprocess)
BORDER_RADIUS = 1.0  # px (of 256; 2 at 512 px, the same width on the ground); the border target falls from 1 on the outline to 0 this far away, on both sides
INTERIOR_MARGIN = 0.5  # px (of 256; 1 at 512 px); the interior target stops this far inside the outline

# the areas of the dataset's ignore.parquet (data.load_ignore, preprocess.valid_mask)
AREA_REACH = 8.0  # tile px (of 256); the weight of an area fades from w in the polygon to sqrt(w) this far around it, the reach of the audit's lifts

# what the three outputs count for in the loss (loss.Loss)
LAMBDA_INTERIOR = 1.0
LAMBDA_BORDER = 2.0
LAMBDA_VECTOR = 4.0

# the optimizer (AdamW)
WEIGHT_DECAY = 1e-4  # decoupled: each step shrinks the weights by the learning rate x this
GRAD_ACCUM = 1  # batches per optimizer step, for a machine that cannot fit --batch-size at once

# the learning rate over the run (schedule.lr_at)
LEARNING_RATE = 1e-3  # of AdamW; the peak of the schedule
LR_SCHEDULE: str = "cosine"  # constant, or cosine: a linear warmup to LEARNING_RATE, then a cosine decay to MIN_LR at the last step
WARMUP_STEPS = 500  # optimizer steps of the warmup, from 1% of LEARNING_RATE up to it
MIN_LR = 1e-5  # the learning rate at the last step of the cosine

TRAIN_SPLIT = "train"

# the splits: the epoch with the lowest loss on VAL_SPLIT is the best one, and TEST_SPLIT is scored once with it, at the end
VAL_SPLIT = "validation"
TEST_SPLIT = "test"
PATIENCE = 3  # epochs without a new lowest loss on VAL_SPLIT after which the run stops; the best epoch is kept, whatever the training loss does

assert DECODER_HIDDEN >= 32 and DECODER_HIDDEN % 32 == 0 and DECODER_FINE in (1, 2, 4), "the trunk is a multiple of 32 channels and fine 1, 2 or 4"
assert LR_SCHEDULE in ("constant", "cosine") and WARMUP_STEPS >= 0 and 0 <= MIN_LR <= LEARNING_RATE and WEIGHT_DECAY >= 0 and GRAD_ACCUM >= 1, "see the comments"
