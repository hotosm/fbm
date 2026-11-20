"""The numbers of the fine-tuning benchmark. Change one here, not with a flag: the results of two runs are only comparable when these are the same."""

# the split of the projects (split.py)
SPLIT = "test"  # the projects that no model is trained on
POOL_POLYGONS = 200  # labels the pool of a project holds at least: the most a fine-tune can use (the fine-tuning benchmark of hot-metrics is split at 200)
SEED = 0  # of the seed tile the pool grows from

# the fine-tune (train.py)
WHOLE_DECODER = False  # train every weight of the decoder; False trains only its output head
STEPS = 300  # optimizer steps at most, whatever the number of polygons: a small pool is seen more often
BATCH_SIZE = 8  # windows per step, drawn with replacement from the pool's tiles
LEARNING_RATE = 3e-5  # of AdamW; the peak of the schedule (train.lr_at)
WARMUP_STEPS = 25  # linear, from 1% of LEARNING_RATE up to it; then a cosine decay to MIN_LR at step STEPS
MIN_LR = 1e-6
WEIGHT_DECAY = 1e-4
L2_TO_BASE = 1e-4  # multiplier of the sum of squared changes to the head's weights and bias
EARLY_VAL_STEPS = (1, 2, 5, 10)  # additional checkpoint checks before the regular schedule
VAL_EVERY = 25  # steps between regular validations on the rest of the pool
PATIENCE = 4  # regular validations without a new lowest loss after which the fine-tune stops

# tiles of the training split that look like the project (match.py), trained on next to the pool; 0 = the pool alone
MATCHED_TILES = 400  # chosen per project by the buildings the published model predicts on all its tiles
MATCHED_SHARE = 0.5  # of each batch
RECOLOUR_MATCHED = True  # the matched windows take the colours of one of the project's reference tiles
AUGMENT_MATCHED = False  # the matched windows get the training's colour augmentation too (after the recolouring)
REFERENCES = 16  # tiles spread over the project whose colours the matched windows take

# the watershed settings retuned on what the user has (retune.py): each run is scored again with them as `<run>-ws<source>`
RETUNE_SOURCES = (
    "pool",
    "both",
)  # pool: the N labels' tiles; both: those and the matched tiles, the pool counting as much as the matched together
RETUNE_ROUNDS = 6  # of the sweep, as the training's
