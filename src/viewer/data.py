"""Two dataset versions, the tiles where their labels differ, and what the review page draws for a tile.

A source is what `open_dataset` takes (a local version folder such as `outputs/<run>`, or `hub:<repo>@<revision>`), or a
version tag of `DATASET_REPO` such as `v0.0`.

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
    if re.fullmatch(r"v\d+(\.\d+)*", spec):  # a version tag: v1, v0.2, ...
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
    union = cast(BaseGeometry, shapely.union_all(shapes)).intersection(box(0, 0, SIZE, SIZE))
    # make_valid can leave stray lines and points in a collection, and GEOS cannot overlay a collection of mixed dimensions
    return shapely.union_all([p for p in shapely.get_parts(union) if p.geom_type in ("Polygon", "MultiPolygon")])


def label_overlap(ga: list[bytes], gb: list[bytes], bounds: Bounds) -> tuple[float, float]:
    """The IoU of the label coverage of A and B, and the area (pixels) that only one of them covers."""
    ua, ub = _union_px(ga, bounds), _union_px(gb, bounds)
    union, both = ua.union(ub).area, ua.intersection(ub).area
    return 1.0 if union == 0 else both / union, union - both


@dataclass
class TileDiff:
    key: str
    in_a: bool
    in_b: bool
    n_a: int  # buildings
    n_b: int
    iou: float | None  # of the label coverage, None when one version lacks the tile
    changed: float  # pixels of the tile that only one version labels as building


def diff_tile(a: Labels, b: Labels, key: str) -> TileDiff:
    ga, gb = a.geoms.get(key), b.geoms.get(key)
    _, x, y = parse_key(key)
    iou, changed = (1.0, 0.0) if ga == gb else label_overlap(ga or [], gb or [], tile_bounds(x, y))
    return TileDiff(key, ga is not None, gb is not None, len(ga or []), len(gb or []),
                    round(iou, 4) if ga is not None and gb is not None else None, round(changed, 1))


def most_different(a: Labels, b: Labels, shared_only: bool = False) -> list[TileDiff]:
    """Every tile whose labels differ, or that only one version has, most different first: the largest area labelled by
    only one version (by IoU instead, a tile with one sliver of a building moved off it would come first), then the
    largest change in the number of buildings. `shared_only` leaves out the tiles that only one version has, e.g. the
    ones a step dropped, which say nothing about the labels."""
    keys = [k for k in a.geoms.keys() | b.geoms.keys() if a.geoms.get(k) != b.geoms.get(k) and (not shared_only or (k in a.geoms and k in b.geoms))]
    diffs = [diff_tile(a, b, k) for k in keys]
    return sorted(diffs, key=lambda d: (-d.changed, -abs(d.n_b - d.n_a), d.key))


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
