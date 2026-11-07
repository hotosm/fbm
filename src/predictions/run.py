"""One pass over the tiles of a dataset version with one model, writing `channels.parquet` and `polygons.parquet`.

The pass is built for a model that is the slow part: windows over the tiles are read and decoded, batches go to the model one after another, the polygons of the previous batches are made in
worker processes meanwhile (from the stored channels, see `_polygons`), and a part of PART tiles is written as soon as it is complete, so an interrupted run
picks up at the first missing part.
"""

import json
import multiprocessing as mp
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.pool import AsyncResult, Pool
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

from pipeline.tile import Z
from predictions import tta
from predictions.format import (
    LEVELS,
    SIZE,
    Parts,
    channel_table,
    polygon_table,
    to_levels,
)
from predictions.geo import DESCRIBE, Vectorised, vectorise
from predictions.model import PredictionModel
from predictions.strided import StridedStream

_worker_model: PredictionModel | None = None


def _init_worker(model: PredictionModel) -> None:
    global _worker_model
    _worker_model = model


@contextmanager
def worker_pool(model: PredictionModel, processes: int = 8) -> Generator[Pool]:
    """The processes that make polygons for `model`. Make it first thing, before anything that starts threads (reading parquet does) and before the model is loaded, so the
    workers stay plain numpy processes: forking a process that has threads can deadlock, and OpenCV's thread pool does not survive a fork at all."""
    cv2.setNumThreads(1)
    with mp.get_context("fork").Pool(processes, initializer=_init_worker, initargs=(model,)) as pool:
        yield pool


def _polygons(task: tuple[NDArray[np.uint8], int, int]) -> Vectorised:
    """The polygons of tile (x, y) from its stored channels as levels (C, S, S), S = SIZE and the neighbours around the tile: made from nothing else, so the files can make them again."""
    levels, x, y = task
    model = _worker_model
    assert model is not None
    found = model.instances(levels.astype(np.float32) / np.float32(LEVELS - 1))
    scale = found.labels.shape[-1] // levels.shape[-1]
    margin = (levels.shape[-1] - SIZE) // 2 * scale  # a strided stream gives the tile with the channels of its neighbours around it
    return vectorise(found.labels, found.score, x, y, model.simplify_px, regularise=model.regularise, margin=margin)


@dataclass(frozen=True)
class Report:
    tiles: int
    polygons: int
    tiles_with_polygons: int
    foreground_px: int
    area_px: float
    seconds: float
    channels_file: Path
    polygons_file: Path


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run(
    model: PredictionModel,
    stream: StridedStream,
    out: Path,
    prediction_id: str,
    source: str,
    batch: int = 32,
    workers: int = 8,
    device: str | None = None,
    pool: Pool | None = None,
) -> Report:
    """Predict every tile of `stream` with `model`; the files are `<out>/predictions/<prediction_id>/{channels,polygons}.parquet`. Finished parts under `<out>/.work` are kept.
    `pool` is a `worker_pool(model)` made earlier (see there); without one, `workers` processes are started here."""
    if pool is None:
        with worker_pool(model, workers) as own:
            return run(model, stream, out, prediction_id, source, batch, workers, device, own)
    model.check()
    parts = Parts(out / ".work" / prediction_id)
    starts = [a for a, _ in stream.parts()]
    todo = [(a, b) for a, b in stream.parts() if not parts.done(a)]
    left = sum(b - a for a, b in todo)
    _log(f"{len(stream)} tiles of {stream.total}, {len(starts)} parts, {len(todo)} to do")
    t0, done = time.time(), 0
    totals = [0, 0, 0, 0.0]  # polygons, tiles with polygons, foreground px, polygon area px
    model.load(device)
    channel_tables: list[pa.Table] = []
    pending: list[tuple[NDArray[np.intp], AsyncResult[list[Vectorised]]]] = []
    current: int | None = None

    def flush(start: int) -> None:
        parts.write("channels", start, pa.concat_tables(channel_tables))
        tables: list[pa.Table] = []
        for rows, result in pending:
            found = result.get()
            tables.append(polygon_table(stream.keys(rows), stream.tile_xy(rows), [v.instances for v in found]))
            for v in found:
                totals[0] += len(v.instances)
                totals[1] += bool(v.instances)
                totals[2] += v.foreground_px
                totals[3] += v.area_px
        parts.write("polygons", start, pa.concat_tables(tables))
        channel_tables.clear()
        pending.clear()

    for item in stream.batches(todo, batch):
        if current is not None and item.part != current:
            flush(current)
        current = item.part
        assert item.prediction is not None
        levels = {c: to_levels(item.prediction.channels[c]) for c in model.channels}  # (B, S, S): the tiles and their neighbours
        margin = (levels[model.channels[0]].shape[-1] - SIZE) // 2
        stored = {c: v[:, margin : margin + SIZE, margin : margin + SIZE].reshape(len(item.rows), -1) for c, v in levels.items()}
        channel_tables.append(channel_table(stream.keys(item.rows), stored))
        xy = stream.tile_xy(item.rows)
        tasks = [(np.stack([levels[c][i] for c in model.channels]), int(x), int(y)) for i, (x, y) in enumerate(xy)]
        pending.append((item.rows, pool.map_async(_polygons, tasks, chunksize=4)))
        done += len(item.rows)
        if (done // batch) % 20 == 0:
            rate = done / (time.time() - t0)
            _log(f"{done} tiles  {rate:.1f} tiles/s  about {(left - done) / rate / 60:.0f} min left")
    if current is not None:
        flush(current)
    provenance = model.provenance()
    folder = out / "predictions" / prediction_id
    common = {"model": f"{provenance['repo']}@{provenance['revision']}", "src": source, "polygons_by": DESCRIBE}
    shape = {"regularise": json.dumps(model.regularise.describe())} if model.regularise else {}
    common |= {"stride": stream.stride} if stream.stride else {}  # px between the windows that are blended into a tile's maps
    common |= {"tta": json.dumps(tta.TRANSFORMS[model.tta])} if model.tta > 1 else {}  # (quarter turns, mirrored) of the copies averaged
    parts.merge(
        "channels", starts, folder / "channels.parquet", {"size": SIZE, "levels": LEVELS, "channels": ",".join(model.channels), **common}
    )
    parts.merge(
        "polygons",
        starts,
        folder / "polygons.parquet",
        {
            "crs": "EPSG:4326",
            "zoom": Z,
            "grid_px": model.grid,
            "simplify_px": model.simplify_px,
            "postprocess": provenance["postprocess"],
            "score": provenance["score"],
            **shape,
            **common,
        },
    )
    return Report(
        len(stream),
        int(totals[0]),
        int(totals[1]),
        int(totals[2]),
        totals[3],
        time.time() - t0,
        folder / "channels.parquet",
        folder / "polygons.parquet",
    )
