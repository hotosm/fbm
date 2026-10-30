"""Run the detectors over the projects of a dataset version, a project at a time in worker processes, and write the areas of `weights`."""

# pyright: basic
import importlib
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from pipeline.base import Key
from pipeline.ignore import Area, write_ignore
from pipeline.layout import Dataset, open_dataset

from . import calibrate
from .common import (
    KINDS,
    MODELS,
    Detector,
    Issue,
    Predictions,
    load_tiles,
    project_rows,
    sharp_projects,
)
from .weights import tile_areas

MIN_SCORE = 0.15  # the issues with a lower raw score are noise


@dataclass(frozen=True)
class Worker:
    ds: Dataset
    models: list[Predictions]
    curve: calibrate.Curve | None


_worker: Worker | None = None  # what a worker process opened for its projects


def detectors(kinds: Sequence[str]) -> dict[str, Detector]:
    return {kind: importlib.import_module(f"{__package__}.{kind}").detect for kind in kinds}


def audit_project(dataset: str, project: int, limit: int, kinds: Sequence[str], min_score: float) -> tuple[int, list[Issue]]:
    """The tiles of a project that were audited, and the issues with a raw score of `min_score` or more, their confidence calibrated.
    Runs in a worker, which opens the dataset and the models once."""
    global _worker
    if _worker is None:
        _worker = Worker(open_dataset(dataset), [Predictions(name) for name in MODELS], calibrate.load())
    ds, models, curve = _worker.ds, _worker.models, _worker.curve
    found = detectors(kinds)
    tiles, issues = 0, []
    for tile in load_tiles(ds, models, project_rows(ds, project)[: limit or None]):
        tiles += 1
        for detect in found.values():
            for i in detect(tile):
                if i.confidence >= min_score:
                    confidence = calibrate.apply(curve, i.confidence) if curve else i.confidence
                    issues.append(replace(i, confidence=confidence, detail={**i.detail, "raw": i.confidence}))
    return tiles, issues


def audit_dataset(dataset: Path, workers: int) -> dict[Key, list[Area]]:
    """The areas to down-weight in the tiles of `dataset`. The projects without imagery sharper than the dataset's (satellite) and the
    tiles with no predictions are not audited, and have none."""
    ds = open_dataset(str(dataset))
    sharp = sharp_projects()
    projects = sorted((p for p in ds.projects if p in sharp), key=lambda p: -ds.projects[p]["tiles"])  # the big ones first
    by_tile: dict[Key, list[Issue]] = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        futures = {p: pool.submit(audit_project, str(dataset), p, 0, KINDS, MIN_SCORE) for p in projects}
        for done, (project, future) in enumerate(futures.items(), 1):
            tiles, issues = future.result()
            for issue in issues:
                by_tile[issue.key].append(issue)
            print(f"audit [{done}/{len(projects)}] project {project}: {tiles} tiles, {len(issues)} issues", flush=True)
    return {key: tile_areas(key, issues) for key, issues in by_tile.items()}


def write(dataset: Path, workers: int) -> None:
    """Audit `dataset` and write its `ignore.parquet`."""
    areas = audit_dataset(dataset, workers)
    tiles = write_ignore(dataset / "ignore.parquet", areas, KINDS)
    print(f"ignore.parquet: {sum(map(len, areas.values()))} areas in {tiles} tiles", flush=True)
