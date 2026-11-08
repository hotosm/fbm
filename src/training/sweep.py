"""The sweep of the postprocessing settings of a model on strided predictions: the same sweep the training runs (`hot_worker.tune.sweep`), on the blended maps of a sample of the training tiles.

The training's sweep tunes the settings on the maps of single tiles. The strided predictions (`predictions.strided`) are blends of windows with the neighbours of each tile around it, smoother and
without the seams, so the best settings can differ. Every model has a watershed (`PredictionModel.watershed`), so this works for all of them, the references included.
"""

from pathlib import Path

import numpy as np

from predictions.format import LEVELS, SIZE
from predictions.model import PredictionModel
from predictions.strided import MARGIN, StridedStream
from training.hot_worker.config import Config
from training.hot_worker.data import Tiles, load_windowed
from training.hot_worker.metrics import shared_array
from training.hot_worker.runlog import RunLog
from training.hot_worker.tune import Sample, Sweep, draw_samples, sweep
from training.hot_worker.weights import NEUTRAL

TILES = 1000  # tiles of the sample the settings are tuned on, and of the one they are checked on: each needs about 9 windows predicted, which the single tiles do not
PLAIN = "panoptic_tuned_weighted"  # the settings the strided stream starts from (it only needs the network, not the watershed)
STRIDED = "panoptic_tuned_strided"


def sweep_model(model: PredictionModel, cfg: Config, log: RunLog, tiles: int = TILES) -> tuple[Sweep, dict[str, float]]:
    """The strided sweep of a loaded model's watershed settings on `tiles` training tiles of `cfg`'s dataset, checked on `tiles` others: what it found (in px of the maps the
    watershed scored, `model.grid`), and its thresholds in px of the model's own maps, the settings the model takes. It works for every kind of watershed."""
    from pipeline.layout import open_dataset

    train = load_windowed(cfg, "train")
    stream = StridedStream(open_dataset(cfg.dataset if Path(cfg.dataset).is_dir() else f"hub:{cfg.dataset}@{cfg.revision or ''}"), model)

    def sample(positions: np.ndarray) -> Sample:
        order = sorted((int(i) for i in positions), key=lambda i: train.keys[i])  # by project and column, as the stream wants them
        keys = [train.keys[i] for i in order]
        # what the watershed is given when the polygons are made: the stored channels of the strided predictions, decoded
        size = SIZE + 2 * MARGIN
        maps = shared_array(np.uint8, (len(keys), len(model.channels), size * model.grid // SIZE, size * model.grid // SIZE))
        for i, levels in enumerate(
            stream.levels_of(keys)
        ):  # one at a time: a list of the maps and then a copy of it would be twice the memory
            maps[i] = model.watershed.decoded(levels.astype(np.float32) / np.float32(LEVELS - 1), levels.shape[-1] * model.grid // SIZE)
        labelled = Tiles(train.ds, train.indices[order], cfg)
        weights = np.array([train.weights.get(key[0], NEUTRAL)[0] for key in keys])
        return Sample(maps, labelled.labels_of(0, len(labelled)), weights, MARGIN * maps.shape[-1] // (SIZE + 2 * MARGIN))

    tune_at, check_at = draw_samples(len(train), tiles, cfg.seed)
    found = sweep(sample(tune_at), lambda: sample(check_at), cfg.procs, log, model.watershed.at_size(model.grid))
    return found, model.watershed.in_model_px(found.thresholds, model.out_size, model.grid)
