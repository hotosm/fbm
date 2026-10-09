"""Sources for the viewer and the per-tile comparison of two of them.

A source spec is a string:
  hf:<revision>   labels of `DATASET_REPO` (our mirror) at that commit/branch/tag
  local:<name>    `outputs/<name>/labels.jsonl` from `run-pipeline` (plus its `results.csv` metrics);
                  <name> may be nested, e.g. `full_dataset/train`

Tiles are matched by `tile_id`; a tile on only one side (e.g. dropped by a cleaning step) is shown with the other
side empty. Images and bboxes come from the first HF side that has the tile, falling back to the pinned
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
from datasets import Dataset, Image, load_dataset
from huggingface_hub import HfApi
from shapely.affinity import affine_transform
from shapely.geometry import box, shape

from inference.model import DATASET_REPO, DATASET_REVISION, SIZE

OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"
PREFS_FILE = OUTPUTS_DIR / "preferences.jsonl"
SPLITS = ("train", "validation", "test")
# Tile metadata shown in the viewer's info popup: key -> dataset column
INFO_COLUMNS = {"country": "country", "project": "project_name", "project_id": "project_id", "organisation": "organisation"}

_lock = threading.Lock()


@dataclass
class Side:
    labels: dict[str, Any]  # tile_id -> label GeoJSON (raw string for HF, parsed dict for local)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)  # tile_id -> numeric columns


@dataclass
class Base:
    """The HF split that provides images, bboxes and tile metadata."""

    ds: Dataset
    index: dict[str, int]  # tile_id -> row
    bbox: dict[str, tuple[float, float, float, float]]  # tile_id -> (west, south, east, north)
    info: dict[str, dict[str, Any]]  # tile_id -> country, project, organisation, project_id


def list_revisions() -> list[dict[str, str]]:
    try:
        commits = HfApi().list_repo_commits(DATASET_REPO, repo_type="dataset")
    except Exception:  # offline: only the pinned revision
        return [{"id": DATASET_REVISION, "title": "pinned", "date": ""}]
    return [{"id": c.commit_id, "title": c.title, "date": c.created_at.date().isoformat()} for c in commits]


def list_local() -> list[str]:
    return sorted(p.parent.relative_to(OUTPUTS_DIR).as_posix() for p in OUTPUTS_DIR.glob("**/labels.jsonl"))


@cache
def _hf(revision: str, split: str) -> Dataset:
    return load_dataset(DATASET_REPO, split=split, revision=revision).remove_columns("mask")


def _load_hf(revision: str, split: str) -> Side:
    cols = _hf(revision, split).select_columns(["tile_id", "label_geojson"])[:]
    return Side(dict(zip(cols["tile_id"], cols["label_geojson"], strict=True)))


def _flatten_results(path: Path) -> dict[str, dict[str, float]]:
    """Numeric columns of a pipeline `results.csv`; `<step>_info` JSON is flattened to `<step>.<key>`."""
    out: dict[str, dict[str, float]] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            values: dict[str, float] = {}
            for key, value in row.items():
                if key in ("index", "tile_id", "dropped", "dropped_by") or not value:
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
            out[row["tile_id"]] = values
    return out


def _load_local(name: str) -> Side:
    out_dir = OUTPUTS_DIR / name
    with (out_dir / "labels.jsonl").open() as f:
        labels = {row["tile_id"]: row["geojson"] for row in map(json.loads, f)}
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
    """Where to look up a tile's image, bbox and metadata, in order: the HF sides, then the pinned revision."""
    return list(dict.fromkeys([*(s[3:] for s in (a, b) if s.startswith("hf:")), DATASET_REVISION]))


@cache
def load_base(revision: str, split: str) -> Base:
    cols = _hf(revision, split).select_columns(
        ["tile_id", "bbox_west", "bbox_south", "bbox_east", "bbox_north", *INFO_COLUMNS.values()]
    )[:]
    ids = cols["tile_id"]
    return Base(
        ds=_hf(revision, split).select_columns(["image"]).cast_column("image", Image(decode=False)),
        index={t: i for i, t in enumerate(ids)},
        bbox={t: bb for t, *bb in zip(ids, cols["bbox_west"], cols["bbox_south"], cols["bbox_east"], cols["bbox_north"])},
        info={t: {k: cols[c][i] for k, c in INFO_COLUMNS.items()} for i, t in enumerate(ids)},
    )


def find_base(a: str, b: str, split: str, tile_id: str) -> Base:
    for revision in base_revisions(a, b):
        base = load_base(revision, split)
        if tile_id in base.index:
            return base
    raise KeyError(tile_id)


def image_bytes(a: str, b: str, split: str, tile_id: str) -> bytes:
    base = find_base(a, b, split, tile_id)
    return base.ds[base.index[tile_id]]["image"]["bytes"]


def _geometries(labels: Any) -> list[dict]:
    fc = json.loads(labels) if isinstance(labels, str) else labels
    return [f["geometry"] for f in fc["features"] if f.get("geometry")]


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
            hit = todo & base.index.keys()
            bases.update(dict.fromkeys(hit, base))
            todo -= hit
    rows = []
    for tile_id, base in bases.items():
        la, lb = side_a.labels.get(tile_id), side_b.labels.get(tile_id)
        if la is not None and lb is not None and isinstance(la, str) and la == lb:
            ga = gb = _geometries(la)
            identical = True
        else:
            ga = _geometries(la) if la is not None else []
            gb = _geometries(lb) if lb is not None else []
            identical = la is not None and lb is not None and ga == gb
        both = la is not None and lb is not None
        row: dict[str, Any] = {
            "tile_id": tile_id,
            "index": base.index[tile_id],
            "in_a": la is not None,
            "in_b": lb is not None,
            "n_a": len(ga),
            "n_b": len(gb),
            "identical": identical,
            "iou": (1.0 if identical else round(_iou(ga, gb, base.bbox[tile_id]), 4)) if both else None,
            **base.info[tile_id],
            "metrics": {
                f"{prefix}:{k}": v
                for prefix, side in (("A", side_a), ("B", side_b))
                for k, v in side.metrics.get(tile_id, {}).items()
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
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
        for rings in polys:
            out.append(
                " ".join(
                    "M" + " L".join(f"{(x - west) * sx:.2f},{(north - y) * sy:.2f}" for x, y, *_ in ring) + " Z"
                    for ring in rings
                )
            )
    return out


def tile_shapes(a: str, b: str, split: str, tile_id: str) -> dict[str, Any]:
    bbox = find_base(a, b, split, tile_id).bbox[tile_id]
    out: dict[str, Any] = {"size": SIZE}
    for key, spec in (("a", a), ("b", b)):
        labels = load_side(spec, split).labels.get(tile_id)
        out[key] = _paths(_geometries(labels), bbox) if labels is not None else []
    return out


# Preferences: append-only JSONL, last entry per (pair, split, tile) wins. `choice` is the preferred source spec,
# or "unsure" (don't know), so the record doesn't depend on which side was shown as A.


def _pair(a: str, b: str) -> list[str]:
    return sorted([a, b])


def load_prefs(a: str, b: str, split: str) -> dict[str, str]:
    prefs: dict[str, str] = {}
    if PREFS_FILE.exists():
        pair = _pair(a, b)
        with PREFS_FILE.open() as f:
            for rec in map(json.loads, f):
                if rec["pair"] == pair and rec["split"] == split:
                    if rec["choice"]:
                        prefs[rec["tile_id"]] = rec["choice"]
                    else:
                        prefs.pop(rec["tile_id"], None)
    return prefs


def save_pref(a: str, b: str, split: str, tile_id: str, index: int, choice: str, time: str) -> None:
    PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"pair": _pair(a, b), "split": split, "tile_id": tile_id, "index": index, "choice": choice, "time": time}
    with _lock, PREFS_FILE.open("a") as f:
        f.write(json.dumps(rec) + "\n")
