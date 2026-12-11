"""The counts that the metrics of a prediction set are made of, per tile, against the labels of a benchmark: `models/<id>/tile_scores/<benchmark>.parquet` of the metrics
repo, and `results/<benchmark>.json` made of them: for every slice of the benchmark each metric of `schema.json` with its 80% interval, which is that of the difference to the baseline's.

Only the inner part of the tile is scored: production runs the model on strided windows, where what is near a window's edge is covered by the next window, so
the pixel counts leave a frame of `MARGIN` px out, and a label that is not completely inside the tile minus that frame is not scored, nor is the polygon matched to it (the
tile is matched whole first, so a building near the edge costs neither a false negative nor a false positive); a polygon without a label that is not completely inside is left out too.

A row is a tile of the benchmark (`project_id`, `tile_id`), every tile once, with counts and no ratios, so that any slice of tiles can be summed afterwards. A tile with no
label and no prediction is a row of zeros.

| count                 | what                                                                                                             |
|-----------------------|------------------------------------------------------------------------------------------------------------------|
| `tp`, `fp`, `fn`      | buildings: polygons matched one to one to a label at IoU >= 0.5, polygons without a match, labels without a match |
| `sum_iou`             | the IoU of the matched pairs, summed                                                                             |
| `sum_polis`           | the PoLiS distance (Avbelj et al. 2015) in metres of the matched pairs, summed                                   |
| `px_tp`, `px_fp`, `px_fn` | pixels: the mask at 0.5 against the labels rasterised on the same SIZE x SIZE grid, inside the scored part  |
"""

import ast
import json
import multiprocessing as mp
import subprocess
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from multiprocessing.pool import Pool
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from numpy.typing import NDArray
from polymetrics.matching import match
from rasterio.features import rasterize
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from pipeline import tile
from pipeline.layout import KEY, Dataset, open_dataset
from predictions.format import BASELINE, LEVELS, METRICS_REPO, ROW_GROUP, SCHEMA_FILE, SIZE, check_schema, unpack, write_options
from predictions.geo import mercator, pixels

Counts = dict[str, float]  # the counts of one tile, by name
TILE_COUNTS = (
    "tp",
    "fp",
    "fn",
    "sum_iou",
    "sum_polis",
    "px_tp",
    "px_fp",
    "px_fn",
)  # the columns of tile_scores after project_id and tile_id
INTEGER_COUNTS = frozenset({"tp", "fp", "fn", "px_tp", "px_fp", "px_fn"})  # the others are sums of lengths and IoUs


MARGIN = 10  # px of the tile edge that is not scored
INNER = shapely.box(MARGIN, MARGIN, SIZE - MARGIN, SIZE - MARGIN)
MASK_LEVEL = LEVELS // 2  # level 8 of 0..15 is 0.533: the first one above 0.5
IOU_THRESHOLD = 0.5
TILE_SCORES = pa.schema(
    [("project_id", pa.int32()), ("tile_id", pa.string())] + [(n, pa.int32() if n in INTEGER_COUNTS else pa.float32()) for n in TILE_COUNTS]
)


# ---------------------------------------------------------------- one tile


def _pixel_counts(cell: bytes, labels: list[BaseGeometry], x: int, y: int) -> tuple[int, int, int]:
    """(tp, fp, fn) pixels of the mask against the rasterised labels, inside the scored part of the tile."""
    predicted = unpack(cell).reshape(SIZE, SIZE)[MARGIN : SIZE - MARGIN, MARGIN : SIZE - MARGIN] >= MASK_LEVEL
    shapes = [shapely.transform(g, lambda c: pixels(c, x, y, SIZE)) for g in labels]
    truth = (
        np.asarray(rasterize(shapes, out_shape=(SIZE, SIZE), dtype="uint8"), dtype=bool)[MARGIN : SIZE - MARGIN, MARGIN : SIZE - MARGIN]
        if shapes
        else np.zeros_like(predicted)
    )
    return int((predicted & truth).sum()), int((predicted & ~truth).sum()), int((~predicted & truth).sum())


def _inside(g: BaseGeometry, x: int, y: int) -> bool:
    """Whether the lon/lat geometry of tile (x, y) lies completely inside the scored part of the tile."""
    return INNER.contains(shapely.transform(g, lambda c: pixels(c, x, y, SIZE)))


def _edge_free(
    instances: list[tuple[bytes, float]], labels: list[BaseGeometry], x: int, y: int
) -> tuple[list[tuple[bytes, float]], list[BaseGeometry]]:
    """The polygons and labels left to score: match the whole tile, then drop each label that is not inside and the polygon matched to it, and each unmatched polygon that is not inside."""
    shapes = [shapely.from_wkb(w) for w, _ in instances]
    m = match(
        gpd.GeoDataFrame(geometry=[_metres(g) for g in shapes], crs=3857),
        gpd.GeoDataFrame(geometry=[_metres(g) for g in labels], crs=3857),
        IOU_THRESHOLD,
    )
    partner = {int(j): int(i) for i, j in zip(m.pred_idx, m.truth_idx, strict=True)}
    matched = set(partner.values())
    drop = {partner[j] for j, g in enumerate(labels) if j in partner and not _inside(g, x, y)}
    keep_labels = [g for g in labels if _inside(g, x, y)]
    keep_instances = [
        inst for i, (inst, g) in enumerate(zip(instances, shapes, strict=True)) if i not in drop and (i in matched or _inside(g, x, y))
    ]
    return keep_instances, keep_labels


def _metres(g: BaseGeometry) -> BaseGeometry:
    return shapely.transform(g, mercator)


def polis(a: BaseGeometry, b: BaseGeometry) -> float:
    """PoLiS distance between two polygons in the units of their coordinates: the mean distance from the vertices of each one to the outline of the other, averaged over the
    two (Avbelj et al., "A metric for polygon comparison and building extraction evaluation", 2015). Outlines are the exterior rings; the closing vertex is not counted."""

    def polygons(
        g: BaseGeometry,
    ) -> list[Polygon]:  # a multipolygon, or a collection holding one (what cutting a label can leave), down to its polygons
        parts = [g]
        while any(q.geom_type in ("MultiPolygon", "GeometryCollection") for q in parts):
            parts = [r for q in parts for r in (shapely.get_parts(q) if q.geom_type in ("MultiPolygon", "GeometryCollection") else [q])]
        return [q for q in parts if isinstance(q, Polygon) and not q.is_empty]

    def one_way(p: BaseGeometry, q: BaseGeometry) -> float:
        rings = [g.exterior for g in polygons(p)]
        vertices = shapely.points(np.concatenate([shapely.get_coordinates(r)[:-1] for r in rings]))
        return float(shapely.distance(vertices, shapely.multilinestrings([g.exterior for g in polygons(q)])).mean())  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped

    return (one_way(a, b) + one_way(b, a)) / 2


def _objects(instances: list[tuple[bytes, float]], labels: list[BaseGeometry], lat: float) -> Counts:
    """Match the polygons to the labels; coordinates in web mercator, PoLiS scaled to ground metres."""
    predicted_shapes = [_metres(shapely.from_wkb(w)) for w, _ in instances]
    truth_shapes = [_metres(g) for g in labels]
    m = match(gpd.GeoDataFrame(geometry=predicted_shapes, crs=3857), gpd.GeoDataFrame(geometry=truth_shapes, crs=3857), IOU_THRESHOLD)
    tp = len(m.pred_idx)
    ground = np.cos(np.radians(lat))  # a mercator metre is 1 / cos(lat) ground metres long
    pairs = [polis(predicted_shapes[int(i)], truth_shapes[int(j)]) * ground for i, j in zip(m.pred_idx, m.truth_idx, strict=True)]
    return {
        "tp": tp,
        "fp": len(predicted_shapes) - tp,
        "fn": len(truth_shapes) - tp,
        "sum_iou": float(m.iou.sum()),
        "sum_polis": float(sum(pairs)),
    }


def score_tile(task: tuple[bytes, list[tuple[bytes, float]], list[bytes], int, int]) -> Counts:
    """The counts of one tile from its mask cell, its polygons (WKB, score), its labels (WKB) and its tile x, y."""
    cell, instances, labelled, x, y = task
    labels = [g for g in (shapely.make_valid(shapely.from_wkb(w)) for w in labelled) if not g.is_empty]
    labels = [p for g in labels for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]
    px_tp, px_fp, px_fn = _pixel_counts(cell, labels, x, y)
    if labels and instances:
        instances, labels = _edge_free(instances, labels, x, y)
    else:
        labels = [g for g in labels if _inside(g, x, y)]
        instances = [i for i in instances if _inside(shapely.from_wkb(i[0]), x, y)]
    out: Counts = dict.fromkeys(TILE_COUNTS, 0.0)
    if labels or instances:
        out |= _objects(instances, labels, tile.lat(y + 0.5))
    return out | {"px_tp": px_tp, "px_fp": px_fp, "px_fn": px_fn}


# ---------------------------------------------------------------- labels


@dataclass(frozen=True)
class Benchmark:
    folder: Path  # benchmarks/<id> of the metrics repo
    id: str
    dataset: str  # hub:<repo>@<revision>, the labels the benchmark scores against
    tiles: list[tuple[int, int, int]]  # (project_id, tile_x, tile_y) of its tiles, in the order of tiles.parquet
    tile_ids: list[str]
    projects: NDArray[np.int64]  # project_id of each tile
    attributes: Mapping[str, NDArray[np.str_]]  # what to slice by: the value of each tile
    # of an attribute: slices that are several of its values together ("held-out": validation and test)
    groups: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=lambda: dict[str, Mapping[str, tuple[str, ...]]]())

    @property
    def root(self) -> Path:
        """The folder of the metrics repo."""
        return self.folder.parent.parent


HELD_OUT = "held-out"  # the name of the slice of the splits that are not trained on
NOT_TRAINED = ("validation", "test")


def write_benchmark(dataset: Dataset, folder: Path, name: str, description: str) -> None:
    """benchmarks/<id>/ of the metrics repo for a dataset version: every tile of it, whatever its split, with the split and the country of its
    project to slice by. The splits that are not trained on, validation and test, are also a slice together: `split=held-out`. The id is the folder's name."""
    keys = pa.concat_tables(
        [
            pq.read_table(dataset.file(f["path"]), columns=list(KEY)).append_column("split", pa.array([f["split"]] * f["rows"]))
            for f in dataset.files
        ]
    )
    keys = keys.sort_by([(k, "ascending") for k in KEY])
    projects, xs, ys = keys["project_id"].to_pylist(), keys["tile_x"].to_pylist(), keys["tile_y"].to_pylist()
    countries = {int(k): str(v["country"]) for k, v in dataset.manifest["projects"].items()}
    folder.mkdir(parents=True, exist_ok=True)
    held = [split for split in NOT_TRAINED if split in set(keys["split"].to_pylist())]
    meta = {
        "format": FORMAT,
        "id": folder.name,
        "name": name,
        "description": description,
        "dataset": {"repo": str(dataset.manifest["dataset"]["repo"]), "revision": str(dataset.manifest["dataset"]["revision"])},
        "slice_by": [
            {"attribute": "split", "label": "Split", **({"groups": {HELD_OUT: held}} if held else {})},
            {"attribute": "country", "label": "Country"},
        ],
    }
    (folder / "benchmark.json").write_text(json.dumps(meta, indent=1) + "\n")
    table = {
        "project_id": pa.array(projects, pa.int32()),
        "tile_id": [tile.tile_id(x, y) for x, y in zip(xs, ys, strict=True)],
        "tile_x": pa.array(xs, pa.int32()),
        "tile_y": pa.array(ys, pa.int32()),
        "split": keys["split"].to_pylist(),
        "country": [countries[p] for p in projects],
    }
    pq.write_table(pa.table(table), folder / "tiles.parquet")


def load_benchmark(folder: Path) -> Benchmark:
    meta = json.loads((folder / "benchmark.json").read_text())
    if meta["id"] != folder.name:
        raise SystemExit(f"{folder}: the benchmark is called {meta['id']!r}, its folder {folder.name!r}")
    names = [str(s["attribute"]) for s in meta["slice_by"]]
    tiles = pq.read_table(folder / "tiles.parquet", columns=["project_id", "tile_id", "tile_x", "tile_y", *names]).to_pydict()
    projects = np.array(tiles["project_id"], np.int64)
    attributes = {name: np.array(tiles[name], np.str_) for name in names}
    for name, values in attributes.items():  # a project is in one slice as a whole: its tiles are resampled as one unit
        if any(len(set(values[projects == p].tolist())) > 1 for p in np.unique(projects).tolist()):
            raise SystemExit(f"{folder}: {name} has projects with more than one value; slices have to be of whole projects")
    groups = {
        str(s["attribute"]): {str(g): tuple(str(v) for v in values) for g, values in s.get("groups", {}).items()} for s in meta["slice_by"]
    }
    for name, named in groups.items():
        known = set(attributes[name].tolist())
        for group, values in named.items():
            if group in known or not values or not set(values) <= known:
                raise SystemExit(
                    f"{folder}: the group {name}={group} has to be several values of {name} ({sorted(known)}) under a name that is none of them"
                )
    keys = list(zip(tiles["project_id"], tiles["tile_x"], tiles["tile_y"], strict=True))
    return Benchmark(
        folder,
        meta["id"],
        f"hub:{meta['dataset']['repo']}@{meta['dataset']['revision']}",
        keys,
        tiles["tile_id"],
        projects,
        attributes,
        groups,
    )


class Labels:
    """The label polygons of a dataset version by tile (project, x, y)."""

    def __init__(self, dataset: Dataset):
        table = pa.concat_tables([pq.read_table(dataset.file(f["path"]), columns=[*KEY, "labels"]) for f in dataset.files]).combine_chunks()
        self._labels = table["labels"]
        self._row = {
            k: i
            for i, k in enumerate(
                zip(table["project_id"].to_pylist(), table["tile_x"].to_pylist(), table["tile_y"].to_pylist(), strict=True)
            )
        }

    def __len__(self) -> int:
        return len(self._row)

    def get(self, keys: Iterable[tuple[int, int, int]]) -> list[list[bytes] | None]:
        """The WKB of the labels of each tile; None for a tile the version does not have."""
        keys = list(keys)
        found = [i for k in keys if (i := self._row.get(k)) is not None]
        if not found:  # a block of tiles that the version has none of: `take` of an empty list has no type
            return [None] * len(keys)
        by_row = dict(zip(found, self._labels.take(found).to_pylist(), strict=True))
        return [None if (i := self._row.get(k)) is None else [b["geometry"] for b in by_row[i]] for k in keys]


# ---------------------------------------------------------------- a prediction set


@dataclass(frozen=True)
class ScoreReport:
    file: Path  # the tile_scores file
    tiles: int  # tiles of the prediction set
    scored: int  # of them in the benchmark: the rows of the file
    seconds: float
    totals: dict[str, float]  # the counts summed over the scored tiles


def score_set(folder: Path, labels: Labels, benchmark: Benchmark, model_id: str, workers: int = 8, pool: Pool | None = None) -> ScoreReport:
    """Score the prediction set in `folder` (`<root>/predictions/<id>`) on the tiles of `benchmark` into `models/<model_id>/tile_scores/<benchmark>.parquet` of the metrics repo
    around the benchmark (replacing an earlier file). The set has to have every tile of the benchmark, and `labels` too. The set's own files are not touched."""
    channels, polygons = pq.ParquetFile(folder / "channels.parquet"), pq.ParquetFile(folder / "polygons.parquet")
    if channels.metadata.num_rows != polygons.metadata.num_rows:
        raise SystemExit(f"{folder}: channels.parquet has {channels.metadata.num_rows} rows, polygons.parquet {polygons.metadata.num_rows}")
    wanted = set(benchmark.tiles)
    final = benchmark.root / "models" / model_id / "tile_scores" / f"{benchmark.id}.parquet"
    final.parent.mkdir(parents=True, exist_ok=True)
    totals: dict[str, float] = dict.fromkeys(TILE_COUNTS, 0.0)
    t0, scored = time.time(), 0
    own = pool is None
    pool = pool or mp.get_context("spawn").Pool(
        workers
    )  # fresh interpreters: a fork of this process, with its parquet and BLAS threads, can deadlock or crash
    try:
        with pq.ParquetWriter(f"{final}.tmp", TILE_SCORES, **write_options(TILE_SCORES.names)) as out:
            for g in range(channels.metadata.num_row_groups):
                block = channels.read_row_group(g, columns=["project_id", "tile_id", "mask"])
                shapes = polygons.read_row_group(g, columns=["project_id", "tile_x", "tile_y", "instances"])
                xs, ys, projects = shapes["tile_x"].to_pylist(), shapes["tile_y"].to_pylist(), shapes["project_id"].to_pylist()
                if block["project_id"].to_pylist() != projects or block["tile_id"].to_pylist() != [
                    tile.tile_id(x, y) for x, y in zip(xs, ys, strict=True)
                ]:
                    raise SystemExit(f"{folder}: row group {g} of the two files holds different tiles")
                inside = [i for i, k in enumerate(zip(projects, xs, ys, strict=True)) if k in wanted]
                found = labels.get((projects[i], xs[i], ys[i]) for i in inside)
                if None in found:
                    raise SystemExit(f"{folder}: the labels of the benchmark {benchmark.id} lack a tile of it, in row group {g}")
                cells, instances = block["mask"], shapes["instances"].to_pylist()
                tasks = [
                    (cells[i].as_py(), [(b["geometry"], b["score"]) for b in instances[i]], f, xs[i], ys[i])
                    for i, f in zip(inside, found, strict=True)
                    if f is not None
                ]
                rows = pool.map(score_tile, tasks, chunksize=8)
                scored += len(rows)
                for r in rows:
                    for n in TILE_COUNTS:
                        totals[n] += r[n]
                if rows:
                    keys = {"project_id": [projects[i] for i in inside], "tile_id": [block["tile_id"][i].as_py() for i in inside]}
                    out.write_table(
                        pa.table({**keys, **{n: [r[n] for r in rows] for n in TILE_COUNTS}}, schema=TILE_SCORES),
                        row_group_size=ROW_GROUP,
                    )
    finally:
        if own:
            pool.close()
    if scored != len(wanted):
        raise SystemExit(f"{folder} has {scored} of the {len(wanted)} tiles of the benchmark {benchmark.id}")
    final.with_name(final.name + ".tmp").replace(final)
    return ScoreReport(final, channels.metadata.num_rows, scored, time.time() - t0, totals)


def describe(report: ScoreReport) -> str:
    t = report.totals
    tp, rq_den = t["tp"], t["tp"] + (t["fp"] + t["fn"]) / 2
    pq_score = (t["sum_iou"] / tp) * (tp / rq_den) if tp else 0.0
    return f"{report.scored} of {report.tiles} tiles scored in {report.seconds / 60:.1f} min -> {report.file}\n  pooled PQ {pq_score:.4f}  tp {int(tp)} fp {int(t['fp'])} fn {int(t['fn'])}"


# ---------------------------------------------------------------- the results

RESAMPLES = 1000
LEVEL = 0.80  # the share of the draws an interval holds: 80%, as the benchmark shows it
SEED = 0
DIGITS = 4
FORMAT = 1

type Json = float | str | None | list[Json] | dict[str, Json]
type Sums = Mapping[str, NDArray[np.float64]]  # a count (or a metric) by name: a value for each row


@dataclass(frozen=True)
class Schema:
    counts: tuple[str, ...]  # the counts of a tile, in the order of the columns of tile_scores
    metrics: Mapping[str, ast.expr]  # id -> formula over the counts and over other metrics


def load_schema(path: Path) -> Schema:
    """schema.json of the metrics repo: the counts and the formula of every metric over them. The counts have to be the ones this scorer writes."""
    raw = json.loads(path.read_text())
    counts = tuple(c for c in raw["counts"] if c != "tiles")
    if counts != TILE_COUNTS:
        raise SystemExit(
            f"{path} lists the counts {list(counts)}, the scorer writes {list(TILE_COUNTS)}: they have to be the same, in this order"
        )
    metrics = {m["id"]: ast.parse(m["formula"], mode="eval").body for m in raw["metrics"]}
    for name, formula in metrics.items():
        if missing := {n.id for n in ast.walk(formula) if isinstance(n, ast.Name)} - {*counts, *metrics}:
            raise SystemExit(f"{path}: the formula of {name} uses {sorted(missing)}, which are neither counts nor metrics")
    return Schema(counts, metrics)


def _evaluate(node: ast.expr, values: Sums) -> NDArray[np.float64]:
    """A formula over names and numbers with + - * / only; a zero denominator gives NaN."""
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return np.full_like(next(iter(values.values())), float(node.value))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        left, right = _evaluate(node.left, values), _evaluate(node.right, values)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (
                left + right
                if isinstance(node.op, ast.Add)
                else left - right
                if isinstance(node.op, ast.Sub)
                else left * right
                if isinstance(node.op, ast.Mult)
                else left / right
            )
        return np.where(np.isfinite(result), result, np.nan)
    raise SystemExit(f"a formula may only use + - * / numbers and names, not {ast.dump(node)}")


def metrics_of(schema: Schema, sums: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """Every metric of the schema for each row of `sums` (rows, counts); a metric may use the ones after it in the file."""
    values: dict[str, NDArray[np.float64]] = {c: sums[:, i] for i, c in enumerate(schema.counts)}
    pending = dict(schema.metrics)
    while pending:
        ready = [m for m, f in pending.items() if {n.id for n in ast.walk(f) if isinstance(n, ast.Name)} <= values.keys()]
        if not ready:
            raise SystemExit(f"the metrics {sorted(pending)} depend on each other")
        for m in ready:
            values[m] = _evaluate(pending.pop(m), values)
    return {m: values[m] for m in schema.metrics}


def _weighted_mean(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """The mean over the last axis, each value counting by its weight; a project for which the metric is undefined (a zero denominator) is left out."""
    known = np.isfinite(values)
    total = (weights * known).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, np.where(known, values * weights, 0.0).sum(axis=-1) / total, np.nan)


def tile_counts(benchmark: Benchmark, scores: Path) -> NDArray[np.float64]:
    """(tiles, counts) from a tile_scores file, in the order of the benchmark's tiles. Every tile of the benchmark has to be in it exactly once."""
    table = pq.read_table(scores).to_pydict()
    row: dict[tuple[int, str], int] = {}
    for i, key in enumerate(zip(table["project_id"], table["tile_id"], strict=True)):
        if key in row:
            raise SystemExit(f"{scores}: tile {key} twice")
        row[key] = i
    order: list[int] = []
    for key in zip(benchmark.projects.tolist(), benchmark.tile_ids, strict=True):
        if key not in row:
            raise SystemExit(f"{scores} lacks the tile {key} of the benchmark {benchmark.id}")
        order.append(row[key])
    if len(row) != len(order):
        raise SystemExit(f"{scores} has {len(row)} tiles, the benchmark {benchmark.id} {len(order)}")
    return np.array([[table[c][i] for c in TILE_COUNTS] for i in order], np.float64).reshape(len(order), len(TILE_COUNTS))


def baseline_counts(benchmark: Benchmark, model_id: str) -> NDArray[np.float64] | None:
    """The tile counts of the baseline on `benchmark`, which the results of `model_id` are compared with: from the metrics clone around the benchmark, or from the metrics repo when the clone lacks
    them. None for the baseline itself, which is zero away from itself. A benchmark the baseline has no scores on cannot be scored for another model: ship the baseline on it first."""
    if model_id == BASELINE:
        return None
    local = benchmark.root / "models" / BASELINE / "tile_scores" / f"{benchmark.id}.parquet"
    if local.exists():
        return tile_counts(benchmark, local)
    from predictions.models._common import hf_hub_download

    try:
        path = Path(hf_hub_download(METRICS_REPO, f"models/{BASELINE}/tile_scores/{benchmark.id}.parquet", None, "dataset"))
    except Exception as error:  # whatever the hub says (not found, offline): the scores cannot be made without it
        raise SystemExit(
            f"the baseline {BASELINE} has no scores on the benchmark {benchmark.id} in {METRICS_REPO}: ship it on this benchmark first ({error})"
        ) from error
    return tile_counts(benchmark, path)


class _Side(NamedTuple):
    """One model's side of a comparison: what its metrics and their resamples are made of."""

    per_project: NDArray[np.float64]  # (projects, counts)
    weight: NDArray[np.float64]  # of each project: the square root of its labels
    drawn: dict[int, NDArray[np.float64]]  # of each project: RESAMPLES sums of as many of its tiles as it has, drawn with replacement


def _side(ids: NDArray[np.int64], tiles_of: Mapping[int, NDArray[np.intp]], counts: NDArray[np.float64]) -> _Side:
    per_project = np.stack([counts[tiles_of[int(p)]].sum(axis=0) for p in ids])
    labels = per_project[:, TILE_COUNTS.index("tp")] + per_project[:, TILE_COUNTS.index("fn")]
    drawn: dict[int, NDArray[np.float64]] = {}
    for (
        p
    ) in ids.tolist():  # the draws depend only on the project and its number of tiles, so every model on the benchmark is resampled alike
        n = len(tiles_of[p])
        draws = np.random.default_rng([SEED, p]).multinomial(n, np.full(n, 1 / n), size=RESAMPLES)  # as multinomial counts of the tiles
        drawn[p] = draws @ counts[tiles_of[p]]
    return _Side(per_project, np.sqrt(labels), drawn)


def _slice(
    schema: Schema, side: _Side, ids: NDArray[np.int64], units: NDArray[np.intp]
) -> tuple[dict[str, float], dict[str, NDArray[np.float64]]]:
    """The metrics of the projects `units` (positions in `ids`) of one model, and the mean of each metric in each of the RESAMPLES draws."""
    value = {m: float(_weighted_mean(v, side.weight[units])) for m, v in metrics_of(schema, side.per_project[units]).items()}
    return value, _slice_draws(schema, np.stack([side.drawn[int(ids[u])] for u in units]), side.weight[units])


def results(
    benchmark: Benchmark,
    schema: Schema,
    counts: NDArray[np.float64],
    baseline: NDArray[np.float64] | None,
    *,
    scorer: str,
    scored_at: str,
    settings: Mapping[str, float] | None,
) -> dict[str, Json]:
    """results/<benchmark>.json. For every slice (`all`, `attribute=value` for every value of every attribute, and `attribute=group` for every group of values) each metric is the mean of the metric of
    its projects, a project counting by the square root of its labels (tp + fn), so that a large project does not outweigh the rest.

    The interval is that of the model's DIFFERENCE to the baseline, added to the baseline's own score. The projects of the slice are resampled with replacement and then the tiles inside each drawn
    project, RESAMPLES times, for the model and the baseline alike, and the central LEVEL of the differences of the means is taken. The difficulty of the projects, which the models share, cancels, so
    the interval is much narrower than the model's own would be. It says how sure the comparison with the baseline is: it does not include the uncertainty of the baseline's own score, and the
    baseline's own interval has no width. With few projects a resample can only pick a few different sets of them, so the interval is rough: the slice says how many projects it has. The draws depend
    only on the benchmark's tiles, so every model on it is resampled alike. `counts` and `baseline` are (tiles, counts) in the order of the benchmark's tiles; no baseline is the baseline's own results."""
    ids = np.unique(benchmark.projects)
    tiles_of = {int(p): np.flatnonzero(benchmark.projects == p) for p in ids}
    mine = _side(ids, tiles_of, counts)
    theirs = mine if baseline is None else _side(ids, tiles_of, baseline)
    slices: dict[str, NDArray[np.bool_]] = {"all": np.ones(len(ids), np.bool_)}
    for name, values in benchmark.attributes.items():
        by_project = {int(p): str(values[tiles_of[int(p)][0]]) for p in ids}
        slices |= {f"{name}={v}": np.array([by_project[int(p)] == v for p in ids]) for v in sorted(set(by_project.values()))}
        slices |= {
            f"{name}={g}": np.array([by_project[int(p)] in members for p in ids]) for g, members in benchmark.groups.get(name, {}).items()
        }
    out: dict[str, Json] = {}
    for key, member in slices.items():
        units = np.flatnonzero(member)
        entry: dict[str, Json] = {"tiles": int(sum(len(tiles_of[int(ids[u])]) for u in units)), "projects": len(units)}
        value, draws = _slice(schema, mine, ids, units)
        base_value, base_draws = (value, draws) if baseline is None else _slice(schema, theirs, ids, units)
        for m in schema.metrics:
            low, high = _bounds(draws[m] - base_draws[m], base_value[m])
            entry[m] = {"value": _round(value[m]), "low": low, "high": high}
        out[key] = entry
    method: dict[str, Json] = {
        "value": "the metric of the model on the slice",
        "baseline": BASELINE,
        "interval": "the interval of the difference to the baseline's metric over the same resamples, added to the baseline's own: how sure the comparison with the baseline is, without the uncertainty of the baseline's own score",
        "weights": "square root of the labels of the project",
        "resample": "projects, then the tiles of each project, for the model and the baseline alike",
        "resamples": RESAMPLES,
        "level": LEVEL,
        "seed": SEED,
    }
    return {
        "format": FORMAT,
        "scorer": scorer,
        "scored_at": scored_at,
        "settings": None if settings is None else dict(settings),
        "method": method,
        "slices": out,
    }


def _round(value: float) -> float | None:
    return None if np.isnan(value) else round(value, DIGITS)


def _slice_draws(schema: Schema, tile_draws: NDArray[np.float64], weight: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """The mean of every metric in each of the RESAMPLES draws. `tile_draws` is (projects, RESAMPLES, counts): the tile resamples of each project of the slice, and `weight` its projects' weights.
    The projects of each draw come from the generator of SEED alone, so two models on the same slice are drawn alike."""
    projects = len(tile_draws)
    rng = np.random.default_rng(SEED)
    picked = rng.integers(0, projects, size=(RESAMPLES, projects))  # the projects of each draw
    which = rng.integers(0, RESAMPLES, size=(RESAMPLES, projects))  # and which tile resample of each (a project drawn twice gets two)
    sums = tile_draws[picked, which]  # (RESAMPLES, projects, counts)
    metrics = metrics_of(schema, sums.reshape(-1, sums.shape[-1]))
    return {m: _weighted_mean(v.reshape(RESAMPLES, projects), weight[picked]) for m, v in metrics.items()}


def _bounds(draws: NDArray[np.float64], shift: float) -> tuple[float | None, float | None]:
    """The central LEVEL of the draws, moved by `shift`; None where the metric is undefined in all of them."""
    if np.isnan(draws).all():
        return None, None
    tail = (1 - LEVEL) / 2
    return _round(float(np.nanquantile(draws, tail)) + shift), _round(float(np.nanquantile(draws, 1 - tail)) + shift)


def polygon_settings(folder: Path) -> dict[str, float]:
    """The watershed settings that made the polygons of the prediction set in `folder`, from the metadata of its file."""
    metadata = pq.ParquetFile(folder / "polygons.parquet").schema_arrow.metadata or {}
    postprocess: dict[str, dict[str, float]] = json.loads(metadata.get(b"postprocess", b"{}"))
    if "thresholds" not in postprocess:
        raise SystemExit(f"{folder / 'polygons.parquet'} does not say which watershed settings made its polygons")
    return postprocess["thresholds"]


def scorer_commit(code: Path) -> str:
    """The commit of the scoring code in the checkout around `code`, which has to be clean: a score has to be reproducible from the commit it names."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(code.parent), *args], check=True, capture_output=True, text=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the working tree has uncommitted changes: commit them, the results name the commit that scored them")
    return git("rev-parse", "HEAD")


def score_into(folder: Path, benchmark_folder: Path, model_id: str, workers: int, scorer: str) -> None:
    """Score the prediction set in `folder` on the benchmark in `benchmark_folder` (a folder of a clone of the metrics repo): its tile scores and its results file go into `models/<model_id>/` there. `scorer` is the commit of the code that scores (`scorer_commit`)."""
    benchmark = load_benchmark(benchmark_folder)
    if (benchmark.root / "schema.json").exists():
        check_schema(benchmark.root / "schema.json")
    schema = load_schema(SCHEMA_FILE)
    print(f"scoring {folder.name} on the benchmark {benchmark.id} as {model_id}")
    baseline = baseline_counts(benchmark, model_id)  # before the long part: a benchmark the baseline is not on is refused at once
    report = score_set(folder, Labels(open_dataset(benchmark.dataset)), benchmark, model_id, workers)
    print(describe(report))
    content = results(
        benchmark,
        schema,
        tile_counts(benchmark, report.file),
        baseline,
        scorer=scorer,
        scored_at=date.today().isoformat(),
        settings=polygon_settings(folder),
    )
    out = benchmark.root / "models" / model_id / "results" / f"{benchmark.id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content, indent=1) + "\n")
    print(f"results in {out}")
