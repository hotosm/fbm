"""The training recipe: the numbers of a run that are not flags. v1.1-c goes on from the decoder of v1.1-b and trains the ConvNeXt with it (the rest as before).

Change one here to train with another. The worker reads them as `recipe.NAME` when it needs them (not copied into its own
names), so a test can set one. The published models do not depend on these: `Decoder.from_state` reads a model's widths from its
weights, and the run that made it recorded the rest in its config.json.
"""

# the decoder (model.Decoder)
DECODER_HIDDEN = 128  # channels of the trunk where the encoder's maps are fused: a multiple of 32 (GroupNorm's groups)
DECODER_FINE = 2  # multiplier of the channels at 1/4, 1/2 and full size: 1 (the narrow decoder of the models before v0.4-lr-wide), 2 or 4

# the targets (preprocess): the interior and the vector, no perimeter (the models before v1.1-b had one, a tent of 1 px, with weight 2 in the loss)
INTERIOR_MARGIN = 0.0  # px (of 256); the interior target stops this far inside the outline: 0 covers the whole building (0.5 before v1.1-b, to keep it off the perimeter map)

# what the two outputs count for in the loss (loss.Loss)
LAMBDA_INTERIOR = 1.0
LAMBDA_VECTOR = 4.0

# where the run starts: the decoder of a published model (<org>/<repo>/<path in the repo>), or None for a new one. The ConvNeXt always starts from the pretrained DINOv3.
INIT_DECODER: str | None = "LundAISociety/hot-models/v1.1-b/decoder.pt"

# the watershed settings that the validation scores the panoptic quality with, and so picks the best epoch with: in px of the 256 px maps, those the sweep over
# single tiles found for the decoder the run starts from (`panoptic_tuned_weighted` in v1.1-b's metrics.json, tuned on training tiles). The defaults are far from where
# a sweep ends (interior 0.83 against 0.43): v1.1-b's decoder scores PQ 0.580 on the validation split at the defaults and 0.625 at these. They were tuned for that
# decoder, not for the ones this run makes, so the run's own sweep at the end may find others.
VALIDATION_SETTINGS: dict[str, float] = {
    "footprint_interior": 0.43, "flow_steps": 65, "flow_min_px": 3, "min_instance_area": 6,
    "keep_max_area": 150, "keep_bias": -9.5195, "keep_ring": -0.8569, "keep_max": 3.4206, "keep_mean": 4.7497, "keep_vector": 4.024, "keep_perimeter": 0.0,
}  # fmt: skip

# the optimizer (AdamW)
WEIGHT_DECAY = 1e-4  # decoupled: each step shrinks the weights by the learning rate x this
GRAD_ACCUM = 1  # batches per optimizer step, for a machine that cannot fit --batch-size at once

# the learning rate over the run (schedule.lr_at)
LEARNING_RATE = 1e-4  # of AdamW, for the decoder; the peak of the schedule (1e-3 for a new decoder: this one starts from a trained one)
ENCODER_LR_SCALE = 0.1  # the ConvNeXt's learning rate as a share of the decoder's, on the same schedule; the ViT stays frozen
LR_SCHEDULE: str = "cosine"  # constant, or cosine: a linear warmup to LEARNING_RATE, then a cosine decay to MIN_LR at the last step
WARMUP_STEPS = 500  # optimizer steps of the warmup, from 1% of LEARNING_RATE up to it
MIN_LR = 1e-5  # the learning rate at the last step of the cosine

TRAIN_SPLIT = "train"

# the splits: the epoch with the highest panoptic quality on VAL_SPLIT (at VALIDATION_SETTINGS) is the best one, and TEST_SPLIT is scored once with it, at the end
VAL_SPLIT = "validation"
TEST_SPLIT = "test"
PATIENCE = 3  # epochs without a new highest panoptic quality on VAL_SPLIT after which the run stops; the best epoch is kept, whatever the training loss does

assert DECODER_HIDDEN >= 32 and DECODER_HIDDEN % 32 == 0 and DECODER_FINE in (1, 2, 4), "the trunk is a multiple of 32 channels and fine 1, 2 or 4"
assert LR_SCHEDULE in ("constant", "cosine") and WARMUP_STEPS >= 0 and 0 <= MIN_LR <= LEARNING_RATE and WEIGHT_DECAY >= 0 and GRAD_ACCUM >= 1, "see the comments"
assert 0 < ENCODER_LR_SCALE <= 1, "the ConvNeXt is trained, at most as fast as the decoder"
