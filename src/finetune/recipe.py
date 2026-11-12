"""The numbers of the fine-tuning benchmark. Change one here, not with a flag: the results of two runs are only comparable when these are the same."""

# the split of the projects (split.py)
SPLIT = "test"  # the projects that no model is trained on
POOL_POLYGONS = 200  # labels the pool of a project holds at least: the most a fine-tune can use
SEED = 0  # of the seed tile the pool grows from

# the fine-tune (train.py): the decoder only, the encoder stays frozen
STEPS = 300  # optimizer steps at most, whatever the number of polygons: a small pool is seen more often
BATCH_SIZE = 8  # windows per step, drawn with replacement from the pool's tiles
LEARNING_RATE = 1e-4  # constant, AdamW
WEIGHT_DECAY = 1e-4
VAL_EVERY = 25  # steps between two validations on the rest of the pool
PATIENCE = 4  # validations without a new lowest loss after which the fine-tune stops; the decoder with the lowest is kept
