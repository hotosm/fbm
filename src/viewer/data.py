"""Sources for the viewer and the per-tile comparison of two of them.

A source spec is a string:
  hf:<revision>   labels of `DATASET_REPO` at that tag (a version, `v0`), branch or commit
  local:<name>    `outputs/<name>/labels.jsonl` from `run-pipeline` (plus its `results.csv` metrics);
                  <name> may be nested, e.g. `full_dataset/train`

Tiles are matched by key, `<project_id>/<tile_x>/<tile_y>`: the tile name repeats across projects, which then have
different imagery and labels. A tile on only one side (e.g. dropped by a cleaning step) is shown with the other side
empty. Images, bounds and project data come from the first `hf:` side that has the tile, falling back to the pinned
`DATASET_REVISION`.
"""

import csv
import json
import threading
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import shapely
from huggingface_hub import HfApi
from shapely.affinity import affine_transform
from shapely.geometry import box, mapping, shape

from inference.model import DATASET_REPO, DATASET_REVISION, SIZE
from pipeline.layout import Dataset
from pipeline.tile import tile_bounds, tile_id

OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"
PREFS_FILE = OUTPUTS_DIR / "preferences.jsonl"
SPLITS = ("train", "validation", "test")

_lock = threading.Lock()


@dataclass
class Side:
    labels: dict[str, list[dict]]  # key -> the geometries of the tile's buildings (GeoJSON geometry dicts)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)  # key -> numeric columns


@dataclass
class Base:
    """The tiles of one split of a dataset version, which provide images, bounds and tile metadata."""

    ds: Dataset
    keys: list[str]  # position -> key
    rows: dict[str, int]  # key -> global row in `ds`
    bbox: dict[str, tuple[float, float, float, float]]  # key -> (west, south, east, north)
    info: dict[str, dict[str, Any]]  # key -> tile_id, country, project, organisation, project_id


def tile_key(project_id: int, x: int, y: int) -> str:
    return f"{project_id}/{x}/{y}"


def list_revisions() -> list[dict[str, str]]:
    """The dataset's versions (its tags) first, then every commit."""
    try:
        api = HfApi()
        tags = [{"id": t.name, "title": "version", "date": ""} for t in api.list_repo_refs(DATASET_REPO, repo_type="dataset").tags]
        commits = api.list_repo_commits(DATASET_REPO, repo_type="dataset")
    except Exception:  # offline: only the pinned revision
        return [{"id": DATASET_REVISION, "title": "pinned", "date": ""}]
    return [*sorted(tags, key=lambda t: t["id"]), *({"id": c.commit_id, "title": c.title, "date": c.created_at.date().isoformat()} for c in commits)]


def list_local() -> list[str]:
    return sorted(p.parent.relative_to(OUTPUTS_DIR).as_posix() for p in OUTPUTS_DIR.glob("**/labels.jsonl"))


@cache
def _dataset(revision: str) -> Dataset:
    return Dataset(repo=DATASET_REPO, revision=revision)


def _lists(value: Any) -> Any:
    """Nested tuples as lists, the way GeoJSON read back from a file has them, so sides compare equal."""
    return [_lists(v) for v in value] if isinstance(value, tuple | list) else value


def _geometry_dicts(buildings: list[dict]) -> list[dict]:
    out = []
    for b in buildings:
        g = mapping(shapely.from_wkb(b["geometry"]))
        out.append({"type": g["type"], "coordinates": _lists(g["coordinates"])})
    return out


def _load_hf(revision: str, split: str) -> Side:
    ds = _dataset(revision)
    rows = ds.split_rows(split)
    return Side({tile_key(r["project_id"], r["tile_x"], r["tile_y"]): _geometry_dicts(r["labels"]) for r in ds.rows(map(int, rows))})


def _row_key(row: dict[str, Any]) -> str:
    return tile_key(int(row["project_id"]), int(row["tile_x"]), int(row["tile_y"]))


def _flatten_results(path: Path) -> dict[str, dict[str, float]]:
    """Numeric columns of a pipeline `results.csv`; `<step>_info` JSON is flattened to `<step>.<key>`."""
    out: dict[str, dict[str, float]] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            values: dict[str, float] = {}
            for key, value in row.items():
                if key in ("project_id", "tile_x", "tile_y", "dropped", "dropped_by") or not value:
                    continue
                if key.endswith("_info"):
                    for k, v in json.loads(value).items():
                        if isinstance(v, int | float):
                            values[f"{key.removesuffix('_info')}.{k}"] = float(v)
                else:
                    try:
                        values[key] = float(value)
                    except ValueError:
                        pass
            out[_row_key(row)] = values
    return out


def _load_local(name: str) -> Side:
    out_dir = OUTPUTS_DIR / name
    with (out_dir / "labels.jsonl").open() as f:
        labels = {_row_key(row): [x["geometry"] for x in row["geojson"]["features"] if x.get("geometry")] for row in map(json.loads, f)}
    return Side(labels, _flatten_results(out_dir / "results.csv"))


@cache
def load_side(spec: str, split: str) -> Side:
    kind, _, value = spec.partition(":")
    if kind == "hf":
        return _load_hf(value, split)
    if kind == "local":
        return _load_local(value)
    raise ValueError(f"bad source spec {spec!r}")


def base_revisions(a: str, b: str) -> list[str]:
    """Where to look up a tile's image, bounds and metadata, in order: the HF sides, then the pinned revision."""
    return list(dict.fromkeys([*(s[3:] for s in (a, b) if s.startswith("hf:")), DATASET_REVISION]))


@cache
def load_base(revision: str, split: str) -> Base:
    ds = _dataset(revision)
    rows = [int(r) for r in ds.split_rows(split)]
    cols = ds.keys.to_pydict()
    keys = [tile_key(cols["project_id"][r], cols["tile_x"][r], cols["tile_y"][r]) for r in rows]
    info = {}
    for key, r in zip(keys, rows, strict=True):
        p = ds.projects[cols["project_id"][r]]
        info[key] = {"tile_id": tile_id(cols["tile_x"][r], cols["tile_y"][r]), "country": p["country"], "project": p["name"],
                     "project_id": cols["project_id"][r], "organisation": p["organisation"]}
    return Base(
        ds=ds,
        keys=keys,
        rows=dict(zip(keys, rows, strict=True)),
        bbox={k: tile_bounds(cols["tile_x"][r], cols["tile_y"][r]) for k, r in zip(keys, rows, strict=True)},
        info=info,
    )


def find_base(a: str, b: str, split: str, key: str) -> Base:
    for revision in base_revisions(a, b):
        base = load_base(revision, split)
        if key in base.rows:
            return base
    raise KeyError(key)


def image_bytes(a: str, b: str, split: str, key: str) -> bytes:
    base = find_base(a, b, split, key)
    return next(base.ds.rows([base.rows[key]]))["image"]


def _polygons(g: dict) -> list:
    """The polygons (each a list of rings) of a Polygon or MultiPolygon geometry; other types have none."""
    return [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []


def _n_vertices(geoms: list[dict]) -> int:
    return sum(len(ring) for g in geoms for rings in _polygons(g) for ring in rings)


def _to_pixels(bbox: tuple[float, float, float, float]) -> list[float]:
    """Affine (shapely order) mapping lon/lat to pixels of a SIZE x SIZE tile, y down."""
    west, south, east, north = bbox
    sx, sy = SIZE / (east - west), SIZE / (north - south)
    return [sx, 0, 0, -sy, -west * sx, north * sy]


def _union_px(geoms: list[dict], bbox: tuple[float, float, float, float]) -> shapely.Geometry:
    m = _to_pixels(bbox)
    shapes = [affine_transform(shapely.make_valid(shape(g)), m) for g in geoms]
    return shapely.union_all(shapes).intersection(box(0, 0, SIZE, SIZE))


def _iou(ga: list[dict], gb: list[dict], bbox: tuple[float, float, float, float]) -> float:
    ua, ub = _union_px(ga, bbox), _union_px(gb, bbox)
    union = ua.union(ub).area
    return 1.0 if union == 0 else ua.intersection(ub).area / union


@cache
def compare(a: str, b: str, split: str) -> list[dict[str, Any]]:
    """One row per tile on either side: presence on each side, counts, identical flag, label IoU (None when a side
    lacks the tile), tile metadata and, under `metrics`, each side's pipeline columns as `A:<column>` /
    `B:<column>` (whatever the run's steps wrote)."""
    with _lock:  # loading a split is slow and memory heavy; don't do it twice concurrently
        side_a, side_b = load_side(a, split), load_side(b, split)
        bases: dict[str, Base] = {}
        todo = side_a.labels.keys() | side_b.labels.keys()
        for revision in base_revisions(a, b):  # the pinned fallback is only loaded if a tile needs it
            if not todo:
                break
            base = load_base(revision, split)
            hit = todo & base.rows.keys()
            bases.update(dict.fromkeys(hit, base))
            todo -= hit
    rows = []
    for key, base in bases.items():
        ga, gb = side_a.labels.get(key), side_b.labels.get(key)
        both = ga is not None and gb is not None
        identical = both and ga == gb
        ga, gb = ga or [], gb or []
        row: dict[str, Any] = {
            "key": key,
            "index": base.rows[key],
            "in_a": key in side_a.labels,
            "in_b": key in side_b.labels,
            "n_a": len(ga),
            "n_b": len(gb),
            "v_a": _n_vertices(ga),
            "v_b": _n_vertices(gb),
            "identical": identical,
            "iou": (1.0 if identical else round(_iou(ga, gb, base.bbox[key]), 4)) if both else None,
            **base.info[key],
            "metrics": {
                f"{prefix}:{k}": v
                for prefix, side in (("A", side_a), ("B", side_b))
                for k, v in side.metrics.get(key, {}).items()
            },
        }
        rows.append(row)
    rows.sort(key=lambda r: r["index"])
    return rows


def _paths(geoms: list[dict], bbox: tuple[float, float, float, float]) -> list[str]:
    """SVG path data (pixel coords) for each polygon; holes are separate subpaths (use fill-rule evenodd)."""
    west, south, east, north = bbox
    sx, sy = SIZE / (east - west), SIZE / (north - south)
    out = []
    for g in geoms:
        for rings in _polygons(g):
            out.append(
                " ".join(
                    "M" + " L".join(f"{(x - west) * sx:.2f},{(north - y) * sy:.2f}" for x, y, *_ in ring) + " Z"
                    for ring in rings
                )
            )
    return out


def tile_shapes(a: str, b: str, split: str, key: str) -> dict[str, Any]:
    bbox = find_base(a, b, split, key).bbox[key]
    out: dict[str, Any] = {"size": SIZE}
    for side, spec in (("a", a), ("b", b)):
        out[side] = _paths(load_side(spec, split).labels.get(key, []), bbox)
    return out


# Preferences: append-only JSONL, last entry per (pair, split, key) wins. `choice` is the preferred source spec,
# or "unsure" (don't know), so the record doesn't depend on which side was shown as A.


def _pair(a: str, b: str) -> list[str]:
    return sorted([a, b])


def load_prefs(a: str, b: str, split: str) -> dict[str, str]:
    prefs: dict[str, str] = {}
    if PREFS_FILE.exists():
        pair = _pair(a, b)
        with PREFS_FILE.open() as f:
            for rec in map(json.loads, f):
                if rec["pair"] == pair and rec["split"] == split and "key" in rec:
                    if rec["choice"]:
                        prefs[rec["key"]] = rec["choice"]
                    else:
                        prefs.pop(rec["key"], None)
    return prefs


def save_pref(a: str, b: str, split: str, key: str, index: int, choice: str, time: str) -> None:
    PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"pair": _pair(a, b), "split": split, "key": key, "index": index, "choice": choice, "time": time}
    with _lock, PREFS_FILE.open("a") as f:
        f.write(json.dumps(rec) + "\n")
