"""The order in which tiles go into the golden validation set: a fixed queue, so the first n of it are the set of size n.

The labels are what is being checked, so the tiles are described by what a model sees on them (a prediction set,
default unet-efficientnet): how many buildings, how big, how close together and how regular. Each tile falls into one
stratum of

    count   empty, few, many        (no building; at most the median count of the tiles with buildings; more)
    size    small, large            (median building area of the tile, below or above the median over all tiles)
    layout  sparse, dense           (median gap to the nearest other building; fewer than two buildings is sparse)
    shape   regular, irregular      (median area / area of the smallest rotated rectangle around it; round huts and
                                     L shapes are irregular)

and an empty tile only into `empty`. The thresholds are medians over the tiles that can be picked, so they follow the data.

The queue is built in two levels, both with the Sainte-Laguë sequence (a party with weight w that has s seats so far
gets the next one when its w / (2s + 1) is the highest), which shares out any prefix of the queue in proportion to the
weights as closely as whole tiles allow:

1. projects, weighed by their tile count ** PROJECT_POWER (1: in proportion to the data),
2. within a project, its strata, weighed by their tile count ** STRATUM_POWER (0.5: the rare kinds of tile come up
   much sooner than their share, so even a project's first few tiles are of different kinds),
3. within a stratum, the tiles in a random order fixed by the seed.

Ties and the random order come from a hash of the seed and the key, not from Python's `random`, so the queue is the same
on every machine. Every tile of the train and validation splits is in the queue; test is never touched.
"""

import hashlib
import heapq
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow.parquet as pq
import shapely
from huggingface_hub import (
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
)
from numpy.typing import NDArray

from pipeline.base import Key
from pipeline.layout import Dataset
from pipeline.predictions import REPO, REVISION
from pipeline.tile import lat, lon

PREDICTION_SET = "unet-efficientnet"  # the best of the prediction sets, so the one that describes the tiles
SPLITS = ("train", "validation")  # where the golden set is picked from; test stays as it is
PROJECT_POWER = 1.0
STRATUM_POWER = 0.5
M_PER_DEG_LAT = 110_540
M_PER_DEG_LON = 111_320  # at the equator


class QueueItem(TypedDict):
    """A line of queue.jsonl: the rank, key and stratum of a tile, then its TileFeatures."""

    rank: int
    key: str
    stratum: str
    project_id: int
    tile_x: int
    tile_y: int
    split: str
    buildings: int
    coverage: float
    area_m2: float | None
    gap_m: float | None
    rectangularity: float | None


class QueueMeta(TypedDict):
    """queue.json: how the queue was made."""

    dataset: str
    predictions: str
    seed: int
    project_power: float
    stratum_power: float
    drone_only: bool
    drone_projects: dict[str, float]
    thresholds: dict[str, float]
    tiles: int
    made_at: str


@dataclass(frozen=True)
class TileFeatures:
    project_id: int
    tile_x: int
    tile_y: int
    split: str
    buildings: int
    coverage: float  # share of the tile the buildings cover
    area_m2: float | None  # median building area
    gap_m: float | None  # median distance from a building to the nearest other one
    rectangularity: float | None  # median area / smallest rotated rectangle

    @property
    def key(self) -> Key:
        return self.project_id, self.tile_x, self.tile_y


def _to_metres(geoms: NDArray[np.object_], tiles: NDArray[np.int32]) -> NDArray[np.object_]:
    """Polygons in lon/lat to metres from the north-west corner of their tile (`tiles[i]` = (x, y) of geoms[i]), so
    areas and distances of every tile are in one unit."""
    west = np.array([lon(x) for x, _ in tiles])
    north = np.array([lat(y) for _, y in tiles])
    scale = M_PER_DEG_LON * np.cos(np.radians(north))
    counts = shapely.get_num_coordinates(geoms)  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped
    owner = np.repeat(np.arange(len(geoms)), counts)

    def transform(c: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack([(c[:, 0] - west[owner]) * scale[owner], (c[:, 1] - north[owner]) * M_PER_DEG_LAT])

    metres: NDArray[np.object_] = shapely.transform(geoms, transform)
    return metres


def _median(values: NDArray[np.float64]) -> float | None:
    return float(np.median(values)) if len(values) else None


def tile_features(ds: Dataset, prediction_set: str = PREDICTION_SET, revision: str = REVISION) -> list[TileFeatures]:
    """The features of every tile of `ds` in SPLITS, from the buildings of the prediction set."""
    path = hf_hub_download(REPO, f"predictions/{prediction_set}/polygons.parquet", repo_type="dataset", revision=revision)
    table = pq.read_table(path, columns=["project_id", "tile_x", "tile_y", "instances"])
    row_of = {k: i for i, k in enumerate(zip(*(table[c].to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True))}
    instances = table["instances"].combine_chunks()
    offsets = instances.offsets.to_numpy()
    geoms = shapely.from_wkb(instances.values.field("geometry").to_numpy(zero_copy_only=False))
    clipped = instances.values.field("is_clipped").to_numpy(zero_copy_only=False)
    tiles = np.column_stack([np.repeat(table[c].to_numpy(), np.diff(offsets)) for c in ("tile_x", "tile_y")])
    metric = _to_metres(geoms, tiles)
    area = shapely.area(metric)  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped
    with np.errstate(all="ignore"):  # a degenerate sliver has no rectangle; it gets a rectangularity of 0
        rect = area / np.maximum(shapely.area(shapely.minimum_rotated_rectangle(metric)), 1e-9)  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped

    keys = ds.keys.to_pydict()
    split_of = np.empty(len(ds), dtype=object)
    for f, start in zip(ds.files, ds.starts, strict=False):
        split_of[start : start + f["rows"]] = f["split"]
    out: list[TileFeatures] = []
    for i, key in enumerate(zip(keys["project_id"], keys["tile_x"], keys["tile_y"], strict=True)):
        if split_of[i] not in SPLITS:
            continue
        if key not in row_of:
            raise KeyError(f"prediction set {prediction_set!r} has no tile {key}")
        a, b = int(offsets[row_of[key]]), int(offsets[row_of[key] + 1])
        whole = ~clipped[a:b]  # the border cuts pieces off buildings, so sizes and shapes come from the whole ones when there are any
        pick: slice | NDArray[np.intp] = slice(a, b) if not whole.any() else np.arange(a, b)[whole]
        tile_area = (M_PER_DEG_LON * math.cos(math.radians(lat(key[2]))) * (lon(key[1] + 1) - lon(key[1]))) * (
            M_PER_DEG_LAT * (lat(key[2]) - lat(key[2] + 1))
        )
        gap = None
        if b - a >= 2:
            tree = shapely.STRtree(metric[a:b])
            _, dist = tree.query_nearest(metric[a:b], exclusive=True, return_distance=True, all_matches=False)
            gap = _median(dist)
        out.append(
            TileFeatures(
                *key,
                split=str(split_of[i]),
                buildings=int(b - a),
                coverage=float(min(shapely.area(shapely.union_all(metric[a:b])) / tile_area, 1.0)) if b > a else 0.0,  # pyright: ignore[reportUnknownMemberType]  # shapely's stub leaves **kwargs untyped
                area_m2=_median(area[pick]),
                gap_m=gap,
                rectangularity=_median(rect[pick]),
            )
        )
    return out


@dataclass(frozen=True)
class Thresholds:
    buildings: float  # the median count of the tiles with buildings
    area_m2: float
    gap_m: float
    rectangularity: float


def thresholds(tiles: list[TileFeatures]) -> Thresholds:
    def med(values: list[float | None]) -> float:
        return float(np.median([v for v in values if v is not None]))

    built = [t for t in tiles if t.buildings]
    return Thresholds(
        buildings=med([t.buildings for t in built]),
        area_m2=med([t.area_m2 for t in built]),
        gap_m=med([t.gap_m for t in built]),
        rectangularity=med([t.rectangularity for t in built]),
    )


def stratum(t: TileFeatures, th: Thresholds) -> str:
    """`empty`, or count/size/layout/shape, e.g. `many/small/dense/regular`."""
    if not t.buildings:
        return "empty"
    assert t.area_m2 is not None and t.rectangularity is not None
    return "/".join(
        [
            "few" if t.buildings <= th.buildings else "many",
            "small" if t.area_m2 <= th.area_m2 else "large",
            "sparse" if t.gap_m is None or t.gap_m > th.gap_m else "dense",
            "regular" if t.rectangularity >= th.rectangularity else "irregular",
        ]
    )


def _hash(seed: int, *parts: object) -> int:
    return int.from_bytes(hashlib.blake2b(f"{seed}:{':'.join(map(str, parts))}".encode(), digest_size=8).digest())


def sainte_lague[T](groups: dict[T, Iterator[Key]], weights: dict[T, float], tiebreak: Callable[[T], int]) -> Iterator[Key]:
    """The items of the groups, taking the next from the group with the highest weight / (2 * taken + 1) each time, until
    every group is empty. Any prefix is shared out between the groups in proportion to their weights."""
    heap = [(-weights[g], tiebreak(g), i, g) for i, g in enumerate(groups)]  # i keeps the heap from comparing groups
    heapq.heapify(heap)
    taken: dict[T, int] = defaultdict(int)
    while heap:
        _, tb, i, g = heapq.heappop(heap)
        item = next(groups[g], None)
        if item is None:
            continue  # empty: the group drops out and the others share its turns
        yield item
        taken[g] += 1
        heapq.heappush(heap, (-weights[g] / (2 * taken[g] + 1), tb, i, g))


def queue(
    tiles: list[TileFeatures], seed: int = 0, project_power: float = PROJECT_POWER, stratum_power: float = STRATUM_POWER
) -> tuple[list[Key], dict[Key, str], Thresholds]:
    """Every tile's key in the order they go into the golden set, each tile's stratum, and the thresholds used."""
    th = thresholds(tiles)
    strata = {t.key: stratum(t, th) for t in tiles}
    members: dict[int, dict[str, list[Key]]] = defaultdict(lambda: defaultdict(list))
    for t in tiles:
        members[t.project_id][strata[t.key]].append(t.key)

    def project_order(project_id: int) -> Iterator[Key]:
        groups = {s: iter(sorted(keys, key=lambda k: _hash(seed, *k))) for s, keys in members[project_id].items()}
        weights = {s: len(keys) ** stratum_power for s, keys in members[project_id].items()}
        return sainte_lague(groups, weights, lambda s: _hash(seed, project_id, s))

    projects = {p: project_order(p) for p in members}
    weights = {p: sum(map(len, members[p].values())) ** project_power for p in members}
    order = list(sainte_lague(projects, weights, lambda p: _hash(seed, p)))
    return order, strata, th


def write_queue(out: Path, tiles: list[TileFeatures], order: list[Key], strata: dict[Key, str], meta: QueueMeta) -> None:
    """`queue.jsonl` (one tile per line, in queue order, with its stratum and features) and `queue.json` (how it was made)."""
    out.mkdir(parents=True, exist_ok=True)
    by_key = {t.key: t for t in tiles}
    with (out / "queue.jsonl").open("w") as f:
        for i, key in enumerate(order):
            f.write(json.dumps({"rank": i, "key": "/".join(map(str, key)), "stratum": strata[key], **asdict(by_key[key])}) + "\n")
    (out / "queue.json").write_text(json.dumps(meta, indent=1) + "\n")


def read_queue(out: Path) -> tuple[list[QueueItem], QueueMeta]:
    lines = (out / "queue.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines], json.loads((out / "queue.json").read_text())
