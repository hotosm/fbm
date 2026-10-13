"""Two dataset versions, the tiles where their labels differ, and what the review page draws for a tile.

A source is what `open_dataset` takes (a local version folder such as `outputs/<run>`, or `hub:<repo>@<revision>`), or a
version tag of `DATASET_REPO` such as `v0`.

Tiles are matched by key, `<project_id>/<tile_x>/<tile_y>`: the tile name repeats across projects, which then have
different imagery and labels.
"""

import re
from dataclasses import dataclass
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from shapely.affinity import affine_transform
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from inference.model import DATASET_REPO, SIZE
from pipeline.layout import KEY, Dataset, open_dataset
from pipeline.tile import tile_bounds

Bounds = tuple[float, float, float, float]


def open_source(spec: str) -> Dataset:
    if re.fullmatch(r"v\d+", spec):
        return Dataset(repo=DATASET_REPO, revision=spec)
    return open_dataset(spec)


def tile_key(project_id: int, x: int, y: int) -> str:
    return f"{project_id}/{x}/{y}"


def parse_key(key: str) -> tuple[int, int, int]:
    project_id, x, y = (int(v) for v in key.split("/"))
    return project_id, x, y


@dataclass
class Labels:
    """The labels of every tile of a version, without the images."""

    ds: Dataset
    rows: dict[str, int]  # key -> global row in `ds`
    geoms: dict[str, list[bytes]]  # key -> the WKB outlines of the tile's buildings, so two versions compare byte for byte


def load_labels(ds: Dataset) -> Labels:
    table = pa.concat_tables([pq.read_table(ds.file(f["path"]), columns=[*KEY, "labels"]) for f in ds.files])
    cols = table.to_pydict()
    keys = [tile_key(*k) for k in zip(cols["project_id"], cols["tile_x"], cols["tile_y"], strict=True)]
    return Labels(
        ds=ds,
        rows={k: i for i, k in enumerate(keys)},  # the files concatenated in manifest order are the global rows
        geoms={k: [p["geometry"] for p in labels] for k, labels in zip(keys, cols["labels"], strict=True)},
    )


def _to_pixels(bounds: Bounds) -> list[float]:
    """Affine (shapely order) mapping lon/lat to pixels of a SIZE x SIZE tile, y down."""
    west, south, east, north = bounds
    sx, sy = SIZE / (east - west), SIZE / (north - south)
    return [sx, 0, 0, -sy, -west * sx, north * sy]


def _union_px(geoms: list[bytes], bounds: Bounds) -> BaseGeometry:
    m = _to_pixels(bounds)
    shapes = [affine_transform(shapely.make_valid(shapely.from_wkb(g)), m) for g in geoms]
    clipped = cast(BaseGeometry, shapely.union_all(shapes)).intersection(box(0, 0, SIZE, SIZE))
    # only the areas: make_valid and the clip can leave lines and points, which GEOS cannot overlay with polygons
    return shapely.union_all([p for p in shapely.get_parts(clipped) if p.geom_type in ("Polygon", "MultiPolygon")])


def label_iou(ga: list[bytes], gb: list[bytes], bounds: Bounds) -> float:
    ua, ub = _union_px(ga, bounds), _union_px(gb, bounds)
    union = ua.union(ub).area
    return 1.0 if union == 0 else ua.intersection(ub).area / union


@dataclass
class TileDiff:
    key: str
    in_a: bool
    in_b: bool
    n_a: int  # buildings
    n_b: int
    iou: float | None  # of the label coverage, None when one version lacks the tile


def diff_tile(a: Labels, b: Labels, key: str) -> TileDiff:
    ga, gb = a.geoms.get(key), b.geoms.get(key)
    iou = None
    if ga is not None and gb is not None:
        _, x, y = parse_key(key)
        iou = 1.0 if ga == gb else round(label_iou(ga, gb, tile_bounds(x, y)), 4)
    return TileDiff(key, ga is not None, gb is not None, len(ga or []), len(gb or []), iou)


def most_different(a: Labels, b: Labels) -> list[TileDiff]:
    """Every tile both versions have whose labels differ, most different first: lowest label IoU, then the largest change
    in the number of buildings. A tile only one version has (e.g. dropped by a step) has no labels to compare."""
    keys = [k for k in a.geoms.keys() & b.geoms.keys() if a.geoms[k] != b.geoms[k]]
    diffs = [diff_tile(a, b, k) for k in keys]
    return sorted(diffs, key=lambda d: (d.iou, -abs(d.n_b - d.n_a), d.key))


def svg_paths(geoms: list[bytes], key: str) -> list[str]:
    """SVG path data in SIZE x SIZE pixel coords for each polygon; holes are separate subpaths (use fill-rule evenodd)."""
    _, x, y = parse_key(key)
    west, south, east, north = tile_bounds(x, y)
    sx, sy = SIZE / (east - west), SIZE / (north - south)
    out = []
    for wkb in geoms:
        for polygon in shapely.get_parts(shapely.from_wkb(wkb)):
            rings = [polygon.exterior, *polygon.interiors]
            out.append(" ".join("M" + " L".join(f"{(px - west) * sx:.2f},{(north - py) * sy:.2f}" for px, py, *_ in r.coords) + " Z" for r in rings))
    return out


def images(a: Labels, b: Labels, keys: list[str]) -> dict[str, bytes]:
    """The encoded image of each tile, from A when it has the tile, else from B. Rows are read in order, so each row
    group is read once."""
    out: dict[str, bytes] = {}
    for labels, todo in ((a, [k for k in keys if k in a.rows]), (b, [k for k in keys if k not in a.rows])):
        order = sorted(todo, key=labels.rows.__getitem__)
        for key, row in zip(order, labels.ds.rows(labels.rows[k] for k in order), strict=True):
            out[key] = row["image"]
    return out
