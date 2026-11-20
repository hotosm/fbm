"""The watershed settings of a model of the fine-tuning benchmark retuned on labels its user would have: the N labels of the pool the fine-tune trained on (`pool`), and with
`both` the matched training tiles too (`match`), the pool counting as much as the matched tiles together.

The sweep is the training's (`hot_worker.validate.tune`) on the strided maps the polygons are made from, starting from the model's own settings (the published ones: keep rule
and small gate kept). The run with the retuned settings makes the polygons again from the stored channels of the run with the published ones (`predictions.repolygon`), so
the two differ only in the settings.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from finetune import recipe
from predictions.format import LEVELS, SIZE
from predictions.models.by_dataset import ByDataset
from predictions.repolygon import polygons_again
from predictions.strided import MARGIN, StridedStream
from training.hot_worker.data import Key, Tiles, keys_of
from training.hot_worker.metrics import PanopticPool, shared_array, summary
from training.hot_worker.preprocess import Label, TileXY
from training.hot_worker.runlog import RunLog
from training.hot_worker.tune import Sample
from training.hot_worker.validate import Score, Thresholds, tune

POOL, BOTH = "pool", "both"


class Part(NamedTuple):
    """Labelled tiles the settings are tuned on, in the order the stream wants them (by project and column)."""

    stream: StridedStream
    keys: list[Key]
    labels: list[tuple[Sequence[Label], TileXY]]
    weight: float  # of each tile


def part(stream: StridedStream, tiles: Tiles, weight: float = 1.0) -> Part:
    keys = keys_of(tiles.ds, tiles.indices.tolist())
    labels = tiles.labels_of(0, len(tiles))
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    return Part(stream, [keys[i] for i in order], [labels[i] for i in order], weight)


def weighted_like(pool: Part, matched: Part) -> list[Part]:
    """`both`: the pool's few tiles count as much as the matched ones together."""
    return [pool._replace(weight=len(matched.keys) / len(pool.keys)), matched]


class Retuned(NamedTuple):
    settings: dict[str, float]  # in px of the model's own maps, what `--threshold` takes
    published_pq: float  # on the tune tiles, weighted
    tuned_pq: float
    tiles: int
    labels: int


def retune(model: ByDataset, parts: Sequence[Part], procs: int, log: RunLog) -> Retuned:
    """The settings of `model` (loaded) with the best weighted panoptic quality on `parts`, from its own."""
    keys = sum(len(p.keys) for p in parts)
    side = (SIZE + 2 * MARGIN) * model.grid // SIZE
    maps = shared_array(np.uint8, (keys, len(model.channels), side, side))
    i = 0
    for p in parts:
        for levels in p.stream.levels_of(p.keys):  # one at a time, into the shared array
            maps[i] = model.watershed.decoded(levels.astype(np.float32) / np.float32(LEVELS - 1), levels.shape[-1] * model.grid // SIZE)
            i += 1
    labels = [lab for p in parts for lab in p.labels]
    weights = np.concatenate([np.full(len(p.keys), p.weight) for p in parts])
    sample = Sample(maps, labels, weights, MARGIN * side // (SIZE + 2 * MARGIN))
    watershed = model.watershed
    with PanopticPool(sample.maps, procs, sample.margin) as pool:

        def score(
            thresholds: Thresholds,
        ) -> Score:  # not tune.weighted_score, which starts from the defaults: the keep rule and the small gate stay
            at = watershed.with_settings(thresholds)
            counts = np.array(pool.map([(i, lab, xy, at) for i, (lab, xy) in enumerate(sample.labels)]), np.float64)
            return summary(sample.weights @ counts, len(sample.labels))

        start = watershed.thresholds()
        before = score(start)
        found, best, _ = tune(score, start, log, recipe.RETUNE_ROUNDS)
    return Retuned(
        watershed.in_model_px(found, model.out_size, model.grid), before["pq"], best["pq"], keys, sum(len(lab) for lab, _ in labels)
    )


def write_again(model: ByDataset, run: Path, out: Path, workers: int) -> None:
    """The polygons of the prediction set in `run` made again by `model` (with other settings) into `out`, next to a link to the channels; the file's metadata is that of
    `run` with the new settings."""
    table = polygons_again(model, run / "channels.parquet", workers)
    metadata = dict(pq.ParquetFile(run / "polygons.parquet").schema_arrow.metadata or {})
    postprocess = json.loads(metadata.get(b"postprocess", b"{}"))
    postprocess["thresholds"] = model.watershed.settings()
    metadata[b"postprocess"] = json.dumps(postprocess).encode()
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata(metadata), out / "polygons.parquet")
    link = out / "channels.parquet"
    link.unlink(missing_ok=True)
    link.symlink_to((run / "channels.parquet").resolve())
