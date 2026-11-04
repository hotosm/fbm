"""Per-tile scores of a prediction set against the labels of a dataset version: `metrics/<prediction_id>/<dataset_key>.parquet`, e.g. `metrics/hot-dino-buildings/v0.1.parquet`.

One file per (prediction set, dataset version) pair, so models and dataset versions are many to many: scoring the sets we have on a new version adds files and changes
none. The scores need nothing but the files: the `mask` channel and the polygons of the set, and the label polygons of the dataset version they are compared with.
A row is a tile (`project_id`, `tile_id`, `split`, the split being the one the scored dataset version gives it), in the order of the prediction set; a tile that the
version does not have is not in the file.

| column              | what                                                                                                                         |
|---------------------|------------------------------------------------------------------------------------------------------------------------------|
| `f1`, `iou`         | pixels: the mask at 0.5 against the labels rasterised on the same SIZE x SIZE grid                                           |
| `pq`, `sq`, `rq`    | panoptic quality of the polygons: buildings matched one to one on IoU >= 0.5, `sq` the mean IoU of the matches, `rq` = tp / (tp + (fp + fn) / 2) |
| `polis`             | PoLiS distance (Avbelj et al. 2015) in metres, the mean over the matched pairs; null without a match                         |
| `polymetrics`       | what the polymetrics package reports for the tile at IoU 0.5: tp, fp, fn, precision, recall, f1, mean_iou, map_50, map_50_95, avg_vertices, orthogonality |
| `buildings_found`   | labelled buildings matched by a polygon                                                                                      |
| `buildings_labeled` | labelled buildings on the tile                                                                                               |

A tile with no label and no prediction scores 1.0 on the pixel metrics and null on the polygon ones: there is nothing to match.
"""

import json
import multiprocessing as mp
import os
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from multiprocessing.pool import Pool
from pathlib import Path
from typing import TypeAlias

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import HfApi
from polymetrics import shape
from polymetrics.matching import match
from polymetrics.metrics import map_scores_from, primary_from_match
from rasterio.features import rasterize
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from pipeline import tile
from pipeline.layout import DATASET_REPO, KEY, Dataset, open_dataset
from predictions.format import LEVELS, ROW_GROUP, SIZE, unpack, write_options
from predictions.geo import mercator, pixels

Polymetrics: TypeAlias = dict[str, float | None]
Value: TypeAlias = float | Polymetrics | None
Row: TypeAlias = dict[str, Value]  # the score columns of one tile, by column name


MASK_LEVEL = LEVELS // 2  # level 16 of 0..31 is 0.516: the first one above 0.5
IOU_THRESHOLD = 0.5
POLYMETRICS = pa.struct([(n, pa.float32()) for n in ("precision", "recall", "f1", "mean_iou", "map_50", "map_50_95", "avg_vertices", "orthogonality")] + [(n, pa.int32()) for n in ("tp", "fp", "fn")])
KEYS = pa.schema([("project_id", pa.int32()), ("tile_id", pa.string()), ("split", pa.string())])
SCORES = pa.schema([(n, pa.float32()) for n in ("f1", "iou", "pq", "sq", "rq", "polis")] + [("polymetrics", POLYMETRICS), ("buildings_found", pa.int32()), ("buildings_labeled", pa.int32())])
METRICS = pa.schema([*KEYS, *SCORES])
_NUMBERS = tuple(SCORES.names[:6])


# ---------------------------------------------------------------- one tile


def _pixel_scores(cell: bytes, labels: list[BaseGeometry], x: int, y: int) -> tuple[float, float]:
    predicted = unpack(cell).reshape(SIZE, SIZE) >= MASK_LEVEL
    shapes = [shapely.transform(g, lambda c: pixels(c, x, y, SIZE)) for g in labels]
    truth = np.asarray(rasterize(shapes, out_shape=(SIZE, SIZE), dtype="uint8"), dtype=bool) if shapes else np.zeros((SIZE, SIZE), bool)
    tp, fp, fn = int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def _metres(g: BaseGeometry) -> BaseGeometry:
    return shapely.transform(g, mercator)


def polis(a: BaseGeometry, b: BaseGeometry) -> float:
    """PoLiS distance between two polygons in the units of their coordinates: the mean distance from the vertices of each one to the outline of the other, averaged over the
    two (Avbelj et al., "A metric for polygon comparison and building extraction evaluation", 2015). Outlines are the exterior rings; the closing vertex is not counted."""

    def polygons(g: BaseGeometry) -> list[Polygon]:  # a multipolygon, or a collection holding one (what cutting a label can leave), down to its polygons
        parts = [g]
        while any(q.geom_type in ("MultiPolygon", "GeometryCollection") for q in parts):
            parts = [r for q in parts for r in (shapely.get_parts(q) if q.geom_type in ("MultiPolygon", "GeometryCollection") else [q])]
        return [q for q in parts if isinstance(q, Polygon) and not q.is_empty]

    def one_way(p: BaseGeometry, q: BaseGeometry) -> float:
        rings = [g.exterior for g in polygons(p)]
        vertices = shapely.points(np.concatenate([shapely.get_coordinates(r)[:-1] for r in rings]))
        return float(shapely.distance(vertices, shapely.multilinestrings([g.exterior for g in polygons(q)])).mean())  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped

    return (one_way(a, b) + one_way(b, a)) / 2


def _objects(instances: list[tuple[bytes, float]], labels: list[BaseGeometry], lat: float) -> Row:
    """Match the polygons to the labels and score the tile; coordinates in web mercator like polymetrics, PoLiS scaled to ground metres."""
    predicted_shapes = [_metres(shapely.from_wkb(w)) for w, _ in instances]
    truth_shapes = [_metres(g) for g in labels]
    predicted = gpd.GeoDataFrame(geometry=predicted_shapes, crs=3857)
    truth = gpd.GeoDataFrame(geometry=truth_shapes, crs=3857)
    m = match(predicted, truth, IOU_THRESHOLD)
    core = primary_from_match(m, len(predicted), len(truth))
    scores = np.array([s for _, s in instances], np.float64)
    ap = map_scores_from(m.iou_matrix, scores, len(truth)) if len(predicted) else {"map_50": 0.0, "map_50_95": 0.0}
    tp = int(core["tp"])
    sq = core["mean_iou"]
    rq = tp / (tp + (core["fp"] + core["fn"]) / 2) if tp + core["fp"] + core["fn"] else None
    ground = np.cos(np.radians(lat))  # a mercator metre is 1 / cos(lat) ground metres long
    pairs = [polis(predicted_shapes[int(i)], truth_shapes[int(j)]) * ground for i, j in zip(m.pred_idx, m.truth_idx, strict=True)]
    return {
        "pq": None if rq is None else sq * rq,
        "sq": None if rq is None else sq,
        "rq": rq,
        "polis": float(np.mean(pairs)) if pairs else None,
        "polymetrics": {
            **{k: float(core[k]) for k in ("precision", "recall", "f1", "mean_iou")},
            "map_50": ap["map_50"],
            "map_50_95": ap["map_50_95"],
            "avg_vertices": shape.avg_vertex_count(predicted),
            "orthogonality": shape.orthogonality(predicted),
            "tp": tp,
            "fp": int(core["fp"]),
            "fn": int(core["fn"]),
        },
        "buildings_found": tp,
    }


def score_tile(task: tuple[bytes, list[tuple[bytes, float]], list[bytes] | None, int, int]) -> Row:
    """The score columns of one tile from its mask cell, its polygons (WKB, score), its labels (WKB; None when the label version lacks the tile) and its tile x, y."""
    cell, instances, labelled, x, y = task
    if labelled is None:
        return {}
    labels = [g for g in (shapely.make_valid(shapely.from_wkb(w)) for w in labelled) if not g.is_empty]
    labels = [p for g in labels for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]
    f1, iou = _pixel_scores(cell, labels, x, y)
    out: Row = {"f1": f1, "iou": iou, "buildings_labeled": len(labels), "buildings_found": 0}
    if labels or instances:
        latitude = tile.lat(y + 0.5)
        out |= _objects(instances, labels, latitude)
    return out


# ---------------------------------------------------------------- labels


def label_dataset(spec: str | None) -> tuple[Dataset, str]:
    """The dataset the labels come from and its version name: `v0.1`, `hub:<repo>@<revision>`, a folder, or None for the newest version tag
    (v0.0, v0.1, ..., compared number by number) of the dataset repo."""
    if spec is None:
        tags = [t.name for t in HfApi().list_repo_refs(DATASET_REPO, repo_type="dataset").tags if re.fullmatch(r"v\d+(\.\d+)*", t.name)]
        if not tags:
            raise SystemExit(f"{DATASET_REPO} has no version tag")
        spec = max(tags, key=lambda t: [int(n) for n in t[1:].split(".")])
    dataset = open_dataset(f"hub:{DATASET_REPO}@{spec}" if re.fullmatch(r"v\d+(\.\d+)*", spec) else spec)
    return dataset, str(dataset.manifest["dataset"]["revision"])


class Labels:
    """The label polygons of a dataset version by tile (project, x, y)."""

    def __init__(self, dataset: Dataset):
        table = pa.concat_tables([pq.read_table(dataset.file(f["path"]), columns=[*KEY, "labels"]) for f in dataset.files]).combine_chunks()
        self._labels = table["labels"]
        self._split: list[str] = [f["split"] for f in dataset.files for _ in range(f["rows"])]
        self._row = {k: i for i, k in enumerate(zip(table["project_id"].to_pylist(), table["tile_x"].to_pylist(), table["tile_y"].to_pylist(), strict=True))}

    def __len__(self) -> int:
        return len(self._row)

    def get(self, keys: Iterable[tuple[int, int, int]]) -> list[tuple[str, list[bytes]] | None]:
        """(split, WKB of the labels) of each tile; None for a tile the version does not have."""
        keys = list(keys)
        found = [i for k in keys if (i := self._row.get(k)) is not None]
        if not found:  # a block of tiles that the version has none of: `take` of an empty list has no type
            return [None] * len(keys)
        by_row = dict(zip(found, self._labels.take(found).to_pylist(), strict=True))
        return [None if (i := self._row.get(k)) is None else (self._split[i], [b["geometry"] for b in by_row[i]]) for k in keys]


# ---------------------------------------------------------------- a prediction set


@dataclass(frozen=True)
class ScoreReport:
    file: Path
    tiles: int  # tiles of the prediction set
    scored: int  # of them in the label version: the rows of the file
    seconds: float
    mean: dict[str, float]  # means over the scored tiles

    def summary(self, root: Path) -> dict[str, str | float]:
        """What the manifest says about the file, which is under `root`."""
        return {"file": self.file.relative_to(root).as_posix(), "tiles": self.scored, **{k: round(v, 4) for k, v in self.mean.items() if k in ("f1", "iou", "pq", "polis")}}


def _table(keys: list[dict[str, str | int]], rows: list[Row]) -> pa.Table:
    return pa.table({**{n: [k[n] for k in keys] for n in KEYS.names}, **{n: [r.get(n) for r in rows] for n in SCORES.names}}, schema=METRICS)


def score_set(folder: Path, labels: Labels, dataset_key: str, source: Mapping[str, str | None], workers: int = 8, pool: Pool | None = None) -> ScoreReport:
    """Score the prediction set in `folder` (`<root>/predictions/<id>`) against `labels`, the dataset version `dataset_key`, into `<root>/metrics/<id>/<dataset_key>.parquet`
    (replacing an earlier file). `source` says where the labels come from (repo, revision, commit) and goes in the file's metadata. The set's own files are not touched."""
    channels, polygons = pq.ParquetFile(folder / "channels.parquet"), pq.ParquetFile(folder / "polygons.parquet")
    if channels.metadata.num_rows != polygons.metadata.num_rows:
        raise SystemExit(f"{folder}: channels.parquet has {channels.metadata.num_rows} rows, polygons.parquet {polygons.metadata.num_rows}")
    final = folder.parent.parent / "metrics" / folder.name / f"{dataset_key}.parquet"
    final.parent.mkdir(parents=True, exist_ok=True)
    definition = {
        "prediction": folder.name,
        "dataset": dataset_key,
        "labels": source,
        "mask_threshold": 0.5,
        "iou_threshold": IOU_THRESHOLD,
        "grid_px": SIZE,
        "split": "the split the dataset version gives the tile",
        "polis": "metres, mean over matched pairs",
        "polymetrics": "polymetrics 0.2.2 at iou_threshold",
    }
    schema = METRICS.with_metadata({"scores": json.dumps(definition)})
    t0, scored, sums = time.time(), 0, dict.fromkeys(_NUMBERS, 0.0)
    counts = dict.fromkeys(_NUMBERS, 0)
    own = pool is None
    pool = pool or mp.get_context("spawn").Pool(workers)  # fresh interpreters: a fork of this process, with its parquet and BLAS threads, can deadlock or crash
    try:
        with pq.ParquetWriter(f"{final}.tmp", schema, **write_options(schema.names)) as out:
            for g in range(channels.metadata.num_row_groups):
                block = channels.read_row_group(g, columns=["project_id", "tile_id", "mask"])
                shapes = polygons.read_row_group(g, columns=["project_id", "tile_x", "tile_y", "instances"])
                xs, ys, projects = shapes["tile_x"].to_pylist(), shapes["tile_y"].to_pylist(), shapes["project_id"].to_pylist()
                if block["project_id"].to_pylist() != projects or block["tile_id"].to_pylist() != [f"OAM-{x}-{y}-19" for x, y in zip(xs, ys, strict=True)]:
                    raise SystemExit(f"{folder}: row group {g} of the two files holds different tiles")
                found = labels.get(zip(projects, xs, ys, strict=True))
                tiles = {i: f for i, f in enumerate(found) if f is not None}
                cells, instances = block["mask"], shapes["instances"].to_pylist()
                tasks = [(cells[i].as_py(), [(b["geometry"], b["score"]) for b in instances[i]], f[1], xs[i], ys[i]) for i, f in tiles.items()]
                rows = pool.map(score_tile, tasks, chunksize=8)
                keys = [{"project_id": projects[i], "tile_id": block["tile_id"][i].as_py(), "split": f[0]} for i, f in tiles.items()]
                for r in rows:
                    scored += 1
                    for n in _NUMBERS:
                        v = r.get(n)
                        if isinstance(v, float | int):
                            sums[n] += v
                            counts[n] += 1
                if rows:
                    out.write_table(_table(keys, rows), row_group_size=ROW_GROUP)
    finally:
        if own:
            pool.close()
    os.replace(f"{final}.tmp", final)
    return ScoreReport(final, channels.metadata.num_rows, scored, time.time() - t0, {n: sums[n] / counts[n] for n in _NUMBERS if counts[n]})


def label_source(dataset: Dataset) -> dict[str, str | None]:
    """Where a dataset version's labels come from, for the metadata of a metrics file: the hub repo, revision and the commit that revision pointed to."""
    if dataset.repo is None:
        return {"folder": str(dataset.root)}
    return {"repo": dataset.repo, "revision": dataset.revision, "commit": HfApi().dataset_info(dataset.repo, revision=dataset.revision).sha}


def describe(report: ScoreReport) -> str:
    means = "  ".join(f"{n} {v:.3f}" for n, v in report.mean.items())
    return f"{report.scored} of {report.tiles} tiles scored in {report.seconds / 60:.1f} min -> {report.file}\n  mean {means}"
