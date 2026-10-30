"""The shared pieces of the label audit: tiles as polygons in pixels, the predictions of several models to compare the labels with, and the issues found.

A tile is its labels and the buildings that each of a few models predicts for it (`Predictions`, from `LundAISociety/hot-building-predictions`;
only `polygons.parquet` is read). Everything is in pixels of the tile, y down, so a threshold in pixels means the same on every tile. A
detector (one module each: ghost, hallucination, shift, shedding, merging, geometry) is a function `detect(tile) -> list[Issue]`.
Each issue has an area in the tile and a confidence in [0, 1].
"""

# pyright: basic
# (shapely, pyarrow and cv2 are used directly: their stubs do not describe what the audit calls)
import io
import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
import shapely.affinity
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
from PIL import Image
from shapely import wkb
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from pipeline.base import Key
from pipeline.layout import Dataset, Piece
from pipeline.tile import SIZE, tile_bounds
from predictions.format import LEVELS, unpack

PREDICTIONS_REPO = "LundAISociety/hot-building-predictions"
PREDICTIONS_REVISION = "1c8f8e1484f799dfbe9410955855daf48aca63ef"  # the commit of the prediction sets (2026-10-22): the audit of a version must not change with them
MODELS = (
    "v0.4.1-lr-wide",
    "v0.3-vitl16",
    "v0.3-vitb16",
    "unet-efficientnet",
)  # three of one family and a U-Net, which makes other mistakes
BORDER_FLOOR = 0.75  # the factor at the border itself: the reviews found the issues within 4 px of it right about 0.88 times as often as those further in
SLIVER_AREA = 400.0  # px²: an issue that touches the border counts fully from this area on
SLIVER_FLOOR = 0.4
A_MIN = 40.0  # px²: a smaller shape is a speck or a sliver, not a building to judge


@dataclass(frozen=True)
class Shape:
    geometry: BaseGeometry
    clipped: bool = False  # the tile border cut it, so it may be only the part of a building
    score: float = 1.0  # a prediction: the mean probability inside it; a label: 1
    osm_id: int = 0

    @property
    def area(self) -> float:
        return float(self.geometry.area)


@dataclass(frozen=True)
class AuditTile:
    key: Key
    labels: list[Shape]
    models: list[list[Shape]]  # the buildings each model predicts
    image: np.ndarray | None = None  # the tile's RGB image (uint8, 256 x 256 x 3), for what the models cannot tell: trees, shade, seams
    masks: list[np.ndarray] = field(default_factory=list[np.ndarray])  # the building probability of each model (float32, 256 x 256), when loaded


@dataclass(frozen=True)
class Issue:
    kind: str  # shift, ghost, hallucination, shedding, merging or geometry
    key: Key
    area: BaseGeometry  # where in the tile (px)
    confidence: float
    detail: dict[str, float] = field(default_factory=dict[str, float])


class Detector(Protocol):
    def __call__(self, tile: AuditTile) -> list[Issue]: ...


KINDS = ("shift", "ghost", "hallucination", "shedding", "merging", "geometry")


# ---------------------------------------------------------------- loading


def to_pixels(geometry: BaseGeometry, key: Key) -> BaseGeometry:
    """A geometry in lon/lat as pixels of tile `key`, y down."""
    west, south, east, north = tile_bounds(key[1], key[2])
    sx, sy = SIZE / (east - west), SIZE / (north - south)
    return shapely.affinity.affine_transform(geometry, [sx, 0, 0, -sy, -west * sx, north * sy])


def to_lonlat(geometry: BaseGeometry, key: Key) -> BaseGeometry:
    """A geometry in pixels of tile `key` (y down) as lon/lat: the inverse of `to_pixels`."""
    west, south, east, north = tile_bounds(key[1], key[2])
    return shapely.affinity.affine_transform(geometry, [(east - west) / SIZE, 0, 0, -(north - south) / SIZE, west, north])


def _polygonal(geometry: BaseGeometry) -> BaseGeometry:
    """The polygons of a geometry, made valid; empty when there are none."""
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    parts = [p for p in shapely.get_parts(geometry) if p.geom_type == "Polygon" and not p.is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def label_shapes(pieces: Iterable[Piece], key: Key) -> list[Shape]:
    """The labels of a tile (its stored pieces) as shapes in pixels; the pieces of one osm_id are one shape."""
    by_id: dict[int, list[BaseGeometry]] = {}
    clipped: dict[int, bool] = {}
    for piece in pieces:
        osm_id = piece["osm_id"]
        by_id.setdefault(osm_id, []).append(to_pixels(wkb.loads(piece["geometry"]), key))
        clipped[osm_id] = clipped.get(osm_id, False) or piece["is_clipped"]
    shapes: list[Shape] = []
    for osm_id, geometries in by_id.items():
        g = _polygonal(shapely.union_all(geometries))
        if not g.is_empty:
            shapes.append(Shape(g, clipped[osm_id], 1.0, osm_id))
    return shapes


class Predictions:
    """The buildings one model found on every tile of the dataset, from the polygons of a prediction set, looked up by tile key."""

    def __init__(self, name: str, revision: str = PREDICTIONS_REVISION) -> None:
        path = hf_hub_download(PREDICTIONS_REPO, f"predictions/{name}/polygons.parquet", repo_type="dataset", revision=revision)
        table = pq.read_table(path, columns=["project_id", "tile_x", "tile_y", "instances"])
        keys = zip(*(table[c].to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True)
        instances = table.column("instances").combine_chunks()
        self.name = name
        self._rows = {key: row for row, key in enumerate(keys)}
        self._offsets = instances.offsets.to_numpy()
        self._wkb = pc.struct_field(instances.values, "geometry")
        self._score = pc.struct_field(instances.values, "score").to_numpy(zero_copy_only=False)
        self._clipped = pc.struct_field(instances.values, "is_clipped").to_numpy(zero_copy_only=False)

    def __contains__(self, key: Key) -> bool:
        return key in self._rows

    def shapes(self, key: Key) -> list[Shape]:
        row = self._rows[key]
        start, end = int(self._offsets[row]), int(self._offsets[row + 1])
        geometries = shapely.from_wkb(self._wkb[start:end].to_numpy(zero_copy_only=False))
        out: list[Shape] = []
        for i, g in enumerate(geometries, start):
            g = _polygonal(to_pixels(g, key))
            if not g.is_empty:
                out.append(Shape(g, bool(self._clipped[i]), float(self._score[i])))
        return out


class MaskSource(Protocol):
    def __contains__(self, key: Key) -> bool: ...
    def mask(self, key: Key) -> np.ndarray: ...


class Masks:
    """The building channel (`mask`) of one prediction set: the probability that each pixel of a tile is a building, 32 levels, before the
    model's buildings are cut out of it. Read a row group at a time (the tiles of a project are next to each other), the last one is kept."""

    def __init__(self, name: str, revision: str = PREDICTIONS_REVISION) -> None:
        path = hf_hub_download(PREDICTIONS_REPO, f"predictions/{name}/channels.parquet", repo_type="dataset", revision=revision)
        self._file = pq.ParquetFile(path)
        keys = self._file.read(columns=["project_id", "tile_id"])
        self._row: dict[Key, tuple[int, int]] = {}
        row = 0
        for group in range(self._file.metadata.num_row_groups):
            for offset in range(self._file.metadata.row_group(group).num_rows):
                project, tile_id = keys["project_id"][row].as_py(), keys["tile_id"][row].as_py()
                _, x, y, _ = tile_id.split("-")
                self._row[(project, int(x), int(y))] = (group, offset)
                row += 1
        self._group = -1
        self._cells: list[bytes] = []

    def __contains__(self, key: Key) -> bool:
        return key in self._row

    def mask(self, key: Key) -> np.ndarray:
        group, offset = self._row[key]
        if group != self._group:
            self._cells = self._file.read_row_group(group, columns=["mask"])["mask"].to_pylist()
            self._group = group
        levels = unpack(self._cells[offset]).reshape(SIZE, SIZE)
        return levels.astype(np.float32) / (LEVELS - 1)


def sharp_projects() -> set[int]:
    """The projects whose imagery is sharper than the dataset's tiles (the highres set has a file for them). The others are satellite
    imagery of a quality at which neither the models nor a person can judge the labels, so the audit leaves them out."""
    path = hf_hub_download("LundAISociety/hot-building-segmentation-highres", "manifest.json", repo_type="dataset")
    return {int(p) for p in json.loads(Path(path).read_text())["projects"]}


def project_rows(ds: Dataset, project: int) -> list[int]:
    """The global rows of a project's tiles, in order."""
    return [i for i, p in enumerate(ds.keys.column("project_id").to_pylist()) if p == project]


def load_tiles(ds: Dataset, models: Sequence[Predictions], rows: Iterable[int], masks: Sequence[MaskSource] = ()) -> Iterator[AuditTile]:
    """The tiles at `rows` (ascending reads each row group once) that every model has predictions for; with `masks`, their building channels."""
    for row in ds.rows(rows):
        key = (row["project_id"], row["tile_x"], row["tile_y"])
        if all(key in m for m in models):
            image = np.asarray(Image.open(io.BytesIO(row["image"])).convert("RGB"))
            if all(key in m for m in masks):
                yield AuditTile(key, label_shapes(row["labels"], key), [m.shapes(key) for m in models], image, [m.mask(key) for m in masks])


# ---------------------------------------------------------------- geometry


def raster(g: BaseGeometry, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """The pixels of `g` (px of the tile) in the window whose corner is (x0, y0), as float32 0/1: a pixel is in when its centre is."""
    xs, ys = np.meshgrid(x0 + 0.5 + np.arange(width), y0 + 0.5 + np.arange(height))
    return shapely.contains_xy(g, xs, ys).astype(np.float32)


def union(shapes: Iterable[Shape]) -> BaseGeometry:
    geometries = [s.geometry for s in shapes]
    return shapely.union_all(geometries) if geometries else shapely.Polygon()


def inter_area(a: BaseGeometry, b: BaseGeometry) -> float:
    return float(a.intersection(b).area)


def iou(a: BaseGeometry, b: BaseGeometry) -> float:
    inter = inter_area(a, b)
    return inter / (a.area + b.area - inter) if inter else 0.0


def overlaps(a: Sequence[Shape], b: Sequence[Shape]) -> dict[tuple[int, int], float]:
    """The intersection area of every pair (index in `a`, index in `b`) that overlaps."""
    if not a or not b:
        return {}
    tree = STRtree([s.geometry for s in b])
    pairs: dict[tuple[int, int], float] = {}
    for i, shape in enumerate(a):
        for j in tree.query(shape.geometry, predicate="intersects"):
            area = inter_area(shape.geometry, b[int(j)].geometry)
            if area > 0:
                pairs[(i, int(j))] = area
    return pairs


def agreement(count: int, models: int) -> float:
    """The share of the models that see something."""
    return count / models if models else 0.0


def clamp(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(min(high, max(low, x)))


def size_factor(area: float, full: float = 150.0) -> float:
    """How much an area of this size is believed: a few px² is as likely noise as a building."""
    return clamp(area / full, 0.25, 1.0)


def border_factor(area: BaseGeometry) -> float:
    """Less belief in what lies near the tile border, where the models see no context and a building is cut: BORDER_FLOOR at the border, 1 from
    12 px in. What touches the border is often a sliver, a small piece of a building that is mostly in the next tile, where a label and a
    model building differ by a few pixels: those count for even less, down to SLIVER_FLOOR at no area, and fully from SLIVER_AREA px² on."""
    minx, miny, maxx, maxy = area.bounds
    distance = min(minx, miny, SIZE - maxx, SIZE - maxy)
    near = BORDER_FLOOR + (1.0 - BORDER_FLOOR) * clamp(distance / 12.0)
    sliver = 1.0 if distance > 0.5 else SLIVER_FLOOR + (1.0 - SLIVER_FLOOR) * clamp(area.area / SLIVER_AREA)
    return near * sliver


def centroid_distance(a: BaseGeometry, b: BaseGeometry) -> float:
    return float(np.hypot(a.centroid.x - b.centroid.x, a.centroid.y - b.centroid.y))
