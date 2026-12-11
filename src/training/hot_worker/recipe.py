"""The training recipe: the numbers of a run that are not flags. v1.1-g is v1.1-d (the ViT-L and the ConvNeXt-T at 512 px on the tile) with the 32 px of surroundings on every side given to a small ResNet-18, which sees the whole 320 px window and adds its maps to the ConvNeXt's: the heavy encoders stay on the tile, the ResNet brings the context. It goes on from the decoder of the stage 1 of v1.1-d and trains the ConvNeXt, the ResNet and the decoder, each at its own learning rate.

Change one here to train with another. The worker reads them as `recipe.NAME` when it needs them (not copied into its own
names), so a test can set one. The published models do not depend on these: `Decoder.from_state` reads a model's widths from its
weights, and the run that made it recorded the rest in its config.json.
"""

# the conv encoder, trained with the decoder (the ViT-L is frozen): a DINOv3 ConvNeXt (`facebook/dinov3-convnext-...`) or a timm HRNet (`timm/<name>`, its four branch outputs at 1/4 .. 1/32: `config.CONV_DIMS` has the channels)
CONV_ENCODER: str = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
# the encoders: the ConvNeXt-T sees the image enlarged to CONVNEXT_PX px (its 1/4 stage is averaged down to the decoder's 1/4 trunk, model.encode_both); 0 = as it is. The ViT-L sees the image as it is (VIT_INPUT_PX)
CONVNEXT_PX = 512
# v1.1-d+: the ViT-L sees the image enlarged to this many px as well (32 x 32 tokens at 512 instead of 16 x 16); 0 = as it is (v1.1-d, v1.1-e)
VIT_INPUT_PX = 0
# v1.1-e: the networks take the tile with this many px of the map around it on every side (320 px for a 256 px tile) and predict maps for all of it: the maps of the tile come with a margin that the
# neighbours' margins are merged with (`predictions.strided`). The image has no tile under the surroundings of a tile at the edge of its project (black, as in a window of the training), and no labels there
SURROUND = 32
# v1.1-g: the ViT-L and the conv encoder see the tile and this many px of the surroundings (0: the tile alone); the ResNet sees all SURROUND px. Their maps get zeros where they see no more than the tile
HEAVY_SURROUND = 0
# v1.1-g: a small ResNet (`timm/<name>`, ImageNet weights, trained with the decoder) on the whole window, whose four maps (1/4 .. 1/32) are added to the conv encoder's at the same depth; None = no ResNet
RESNET: str | None = "timm/resnet18.tv_in1k"
# the loss on the surroundings counts less the further out it is: 1 at the border of the tile, falling linearly to this at the edge of the image (the merge takes the neighbours' maps there anyway, `predictions.strided`)
SURROUND_EDGE_WEIGHT = 0.3

# the decoder (model.Decoder)
DECODER_HIDDEN = 128  # channels of the trunk where the encoder's maps are fused: a multiple of 32 (GroupNorm's groups)
DECODER_FINE = 2  # multiplier of the channels at 1/4, 1/2 and full size: 1 (the narrow decoder of the models before v0.4-lr-wide), 2 or 4

# the targets (preprocess): the interior and the vector, no perimeter (the models before v1.1-b had one, a tent of 1 px, with weight 2 in the loss)
INTERIOR_MARGIN = 0.0  # px (of 256); the interior target stops this far inside the outline: 0 covers the whole building (0.5 before v1.1-b, to keep it off the perimeter map)

# what the two outputs count for in the loss (loss.Loss)
LAMBDA_INTERIOR = 1.0
LAMBDA_VECTOR = 4.0

# where the run starts: the decoder of a published model (<org>/<repo>/<path in the repo>), or None for a new one; with another conv encoder than the model's, the projections and statistics of its maps start new (`checkpoint.load_published_decoder`). The conv encoder always starts from its pretrained weights.
INIT_DECODER: str | None = "LundAISociety/hot-models/v1.1-d/stage1/decoder.pt"

# the watershed settings that the validation scores the panoptic quality with, and so picks the best epoch with: in px of the 256 px maps, those the sweep over
# single tiles found for the decoder the run starts from (`panoptic_tuned_weighted` in the metrics.json of v1.1-d's stage 1, `stage1/metrics.json`, tuned on training tiles).
# They were tuned for that decoder, not for the ones this run makes, so the run's own sweep at the end may find others.
VALIDATION_SETTINGS: dict[str, float] = {
    "footprint_interior": 0.48, "flow_steps": 65, "flow_min_px": 6, "min_instance_area": 6,
    "keep_max_area": 150, "keep_bias": -8.5046, "keep_ring": -2.417, "keep_max": 3.6537, "keep_mean": 4.8219, "keep_vector": 2.7602, "keep_perimeter": 0.0,
}  # fmt: skip

# the optimizer (AdamW)
WEIGHT_DECAY = 1e-4  # decoupled: each step shrinks the weights by the learning rate x this
GRAD_ACCUM = 1  # batches per optimizer step, for a machine that cannot fit --batch-size at once

# the learning rate over the run (schedule.lr_at)
LEARNING_RATE = 1e-4  # of AdamW, for the decoder; the peak of the schedule (1e-3 for a new decoder: this one starts from a trained one)
ENCODER_LR_SCALE = 0.03  # the conv encoder's learning rate as a share of the decoder's, on the same schedule; the ViT stays frozen. 0.1 for the ConvNeXt of v1.1-d, 0.05 for v1.1-e and v1.1-f: v1.1-g trains it very slowly
RESNET_LR_SCALE = 0.1  # the same for the ResNet: faster than the ConvNeXt (it has only ImageNet behind it, and its maps are new to the decoder), slower than the decoder
LR_SCHEDULE: str = "cosine"  # constant, or cosine: a linear warmup to LEARNING_RATE, then a cosine decay to MIN_LR at the last step
WARMUP_STEPS = 1500  # optimizer steps of the warmup (about an epoch of 45k tiles at batch 32; 500 for v1.1-d), from 1% of LEARNING_RATE up to it
MIN_LR = 1e-5  # the learning rate at the last step of the cosine

TRAIN_SPLIT = "train"

# the splits: the epoch with the highest panoptic quality on VAL_SPLIT (at VALIDATION_SETTINGS) is the best one, and TEST_SPLIT is scored once with it, at the end
VAL_SPLIT = "validation"
TEST_SPLIT = "test"
PATIENCE = 3  # epochs without a new highest panoptic quality on VAL_SPLIT after which the run stops; the best epoch is kept, whatever the training loss does

assert DECODER_HIDDEN >= 32 and DECODER_HIDDEN % 32 == 0 and DECODER_FINE in (1, 2, 4), "the trunk is a multiple of 32 channels and fine 1, 2 or 4"
assert LR_SCHEDULE in ("constant", "cosine") and WARMUP_STEPS >= 0 and 0 <= MIN_LR <= LEARNING_RATE and WEIGHT_DECAY >= 0 and GRAD_ACCUM >= 1, "see the comments"
assert 0 < SURROUND_EDGE_WEIGHT <= 1, "a weight in (0, 1]"
assert 0 < ENCODER_LR_SCALE <= 1 and 0 < RESNET_LR_SCALE <= 1, "the encoders are trained, at most as fast as the decoder"
assert 0 <= HEAVY_SURROUND <= SURROUND and HEAVY_SURROUND % 32 == 0 and (RESNET is not None or HEAVY_SURROUND == SURROUND), "the encoders see no more than the window; without the ResNet they see all of it"
assert SURROUND % 32 == 0 and SURROUND >= 0, "the surroundings are whole cells of the ViT (16 px) and of the ConvNeXt's deepest stage (32 px)"
