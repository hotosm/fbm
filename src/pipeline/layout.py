"""The dataset layout: a `manifest.json` and tile files, one set per split, sorted by tile key.

    manifest.json                  dataset version, projects, and the tile files with their split, row count and key range
    tiles/<split>-XXXXX.parquet    one row per tile: project_id, tile_x, tile_y, split, image, labels

A tile is identified by its key (project_id, tile_x, tile_y): the z19 tile name repeats across projects, so the project
is part of it. A project is one manifest entry plus a `project_id` on its tiles; its name, country and imagery URL are
not repeated on every row. `labels` lists the buildings on the tile, each cut to the tile exactly (a building that spans
several tiles is one piece per tile, all with the same `osm_id`); `is_clipped` marks the pieces the tile border cut.

The files of a split (`train`, `validation`, `test`) are what the Hugging Face dataset card maps to that split. Within a
split the files are sorted by key, with `ROW_GROUP` rows per row group and a page index, so a viewer can read one tile from a
remote file with a couple of range requests (see `check_version`).
"""

import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import hf_hub_download
from PIL import Image
from shapely import wkb
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, TileMeta
from pipeline.tile import tile_bounds

SPLITS = ("train", "validation", "test")
KEY = ("project_id", "tile_x", "tile_y")
ROW_GROUP = 1000  # about 17 MB of images
PART_ROWS = 8000  # rows per file, a multiple of ROW_GROUP
PAGE_BYTES = 256 * 1024  # a data page holds about fifteen tiles, so one tile is read as a page, not a row group
CLIP_TOLERANCE = 1e-9  # degrees; the source cut buildings to the tile exactly, give or take float noise

BUILDING = pa.struct([("osm_id", pa.int64()), ("geometry", pa.binary()), ("is_clipped", pa.bool_())])
IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])  # what the Hugging Face `Image` feature is stored as
# tells the Hugging Face dataset viewer to show `image` as a picture
_HF_FEATURES = {
    "project_id": {"dtype": "int32", "_type": "Value"},
    "tile_x": {"dtype": "int32", "_type": "Value"},
    "tile_y": {"dtype": "int32", "_type": "Value"},
    "split": {"dtype": "string", "_type": "Value"},
    "image": {"_type": "Image"},
    "labels": [
        {
            "osm_id": {"dtype": "int64", "_type": "Value"},
            "geometry": {"dtype": "binary", "_type": "Value"},
            "is_clipped": {"dtype": "bool", "_type": "Value"},
        }
    ],
}
SCHEMA = pa.schema(
    [
        ("project_id", pa.int32()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("split", pa.string()),
        ("image", IMAGE),
        ("labels", pa.list_(BUILDING)),
    ],
    metadata={b"huggingface": json.dumps({"info": {"features": _HF_FEATURES}}).encode()},
)


# ---------------------------------------------------------------- tiles


# ---------------------------------------------------------------- buildings


def _polygonal(g: BaseGeometry) -> BaseGeometry | None:
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def clip_to_tile(g: BaseGeometry, x: int, y: int) -> BaseGeometry | None:
    """The part of `g` inside tile (x, y), unchanged when it already lies inside. None when nothing is left."""
    west, south, east, north = tile_bounds(x, y)
    minx, miny, maxx, maxy = g.bounds
    t = CLIP_TOLERANCE
    if minx >= west - t and miny >= south - t and maxx <= east + t and maxy <= north + t:
        return g
    return _polygonal(g.intersection(box(west, south, east, north)))


def _touches_border(g: BaseGeometry, x: int, y: int) -> bool:
    west, south, east, north = tile_bounds(x, y)
    c = shapely.get_coordinates(g)
    t = CLIP_TOLERANCE
    return bool(
        (np.abs(c[:, 0] - west) < t).any()
        or (np.abs(c[:, 0] - east) < t).any()
        or (np.abs(c[:, 1] - south) < t).any()
        or (np.abs(c[:, 1] - north) < t).any()
    )


def to_pieces(buildings: Iterable[Building], x: int, y: int) -> list[dict[str, Any]]:
    """Buildings as the stored pieces of tile (x, y): each cut to the tile, with its WKB and whether the border cut it."""
    out = []
    for b in buildings:
        g = clip_to_tile(b.geometry, x, y)
        if g is not None:
            out.append({"osm_id": b.osm_id, "geometry": shapely.to_wkb(g), "is_clipped": _touches_border(g, x, y)})
    return out


def from_pieces(pieces: Iterable[dict[str, Any]]) -> list[Building]:
    return [Building(p["osm_id"], wkb.loads(p["geometry"])) for p in pieces]


# ---------------------------------------------------------------- writing


def build_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Rows with the columns of SCHEMA (`image` as the encoded bytes), sorted by tile key."""
    rows = [{**r, "image": {"bytes": r["image"], "path": None}} for r in rows]
    return pa.Table.from_pylist(rows, schema=SCHEMA).sort_by([(k, "ascending") for k in KEY])


def project_entry(name: str, country: str, organisation: str, imagery_url: str) -> dict[str, Any]:
    return {"name": name.strip(), "country": country, "organisation": organisation, "imagery_url": imagery_url, "tiles": 0, "bbox": None}


def add_tile_to_project(project: dict[str, Any], x: int, y: int) -> None:
    """Count a tile for its project and widen the project's bounding box (west, south, east, north) to include it."""
    west, south, east, north = tile_bounds(x, y)
    project["tiles"] += 1
    b = project["bbox"] or [west, south, east, north]
    project["bbox"] = [min(b[0], west), min(b[1], south), max(b[2], east), max(b[3], north)]


def write_part(table: pa.Table, path: Path) -> None:
    """One tile file: `table` (rows of SCHEMA, sorted by key, all of one split)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # JPEG does not compress and the buildings are small, so nothing is compressed: a read is a copy, not a decode.
    # write_batch_size is how often the page size is checked; the default of 1024 rows would allow a 17 MB page
    pq.write_table(
        table,
        path,
        row_group_size=ROW_GROUP,
        compression="none",
        use_dictionary=["split"],  # pyright: ignore[reportArgumentType] (the stubs only allow a bool)
        write_page_index=True,
        data_page_size=PAGE_BYTES,
        write_batch_size=16,
    )


def write_manifest(
    out: Path,
    projects: dict[int, dict[str, Any]],
    *,
    version: int,
    label: str,
    repo: str,
    commit: str | None = None,
    derived_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `out/manifest.json` for the tile files in `out/tiles` (named `<split>-<n>.parquet`); returns the manifest."""
    files = []
    for split in SPLITS:
        for path in sorted((out / "tiles").glob(f"{split}-*.parquet")):
            keys = pq.read_table(path, columns=list(KEY))
            rows = [keys.slice(i, 1).to_pylist()[0] for i in (0, len(keys) - 1)]
            files.append({"path": f"tiles/{path.name}", "split": split, "rows": len(keys), "first": [rows[0][k] for k in KEY], "last": [rows[1][k] for k in KEY]})
    manifest: dict[str, Any] = {
        "format": 2,
        "dataset": {
            "version": version,
            "label": label,
            "repo": repo,
            "revision": f"v{version}",
            "commit": commit,
            "tiles": sum(f["rows"] for f in files),
            **({"derived_from": derived_from} if derived_from else {}),
        },
        "projects": {str(k): v for k, v in sorted(projects.items(), key=lambda kv: -kv[1]["tiles"])},
        "tile_files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def write_version(table: pa.Table, projects: dict[int, dict[str, Any]], out: Path, **manifest_args: Any) -> dict[str, Any]:
    """Write `table` (sorted by tile key) as tile files of at most PART_ROWS rows per split, plus a manifest, in `out`."""
    out = Path(out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    for old in (out / "tiles").glob("*.parquet"):
        old.unlink()
    splits = table.column("split").to_pylist()
    for split in SPLITS:
        rows = table.filter(pa.array([x == split for x in splits]))  # keeps the key order
        for i, start in enumerate(range(0, len(rows), PART_ROWS)):
            write_part(rows.slice(start, PART_ROWS), out / "tiles" / f"{split}-{i:05d}.parquet")
    manifest = write_manifest(out, projects, **manifest_args)
    if manifest["dataset"]["tiles"] != len(table):
        raise ValueError(f"tiles with a split other than {SPLITS}")
    return manifest


def check_version(out: Path) -> list[str]:
    """What a viewer relies on: keys sorted within a split and unique in the version, every file holding only its split,
    row groups of the planned size, a page index on the image column, and a manifest that agrees with the files.
    Returns the problems found."""
    out = Path(out)
    m = json.loads((out / "manifest.json").read_text())
    problems: list[str] = []
    previous: dict[str, tuple] = {}
    seen: set[tuple] = set()
    rows = 0
    for f in m["tile_files"]:
        pf = pq.ParquetFile(out / f["path"])
        md = pf.metadata
        rows += md.num_rows
        if md.num_rows != f["rows"]:
            problems.append(f"{f['path']}: manifest says {f['rows']} rows, file has {md.num_rows}")
        if max(md.row_group(i).num_rows for i in range(md.num_row_groups)) > ROW_GROUP:
            problems.append(f"{f['path']}: a row group has more than {ROW_GROUP} rows")
        image = next(i for i in range(md.num_columns) if md.row_group(0).column(i).path_in_schema.startswith("image"))
        if not md.row_group(0).column(image).has_offset_index:
            problems.append(f"{f['path']}: no page index")
        keys = list(zip(*(pf.read(columns=[k]).column(0).to_pylist() for k in KEY), strict=True))
        if keys != sorted(keys):
            problems.append(f"{f['path']}: tile keys are not sorted")
        if seen.intersection(keys) or len(set(keys)) != len(keys):
            problems.append(f"{f['path']}: tile keys are not unique")
        seen.update(keys)
        if set(pf.read(columns=["split"]).column(0).to_pylist()) != {f["split"]}:
            problems.append(f"{f['path']}: holds tiles that are not in the {f['split']} split")
        if f["split"] in previous and keys[0] <= previous[f["split"]]:
            problems.append(f"{f['path']}: overlaps the previous {f['split']} file")
        previous[f["split"]] = keys[-1]
        if b"huggingface" not in (pf.schema_arrow.metadata or {}):
            problems.append(f"{f['path']}: no Hugging Face features, so the viewer would not show the images")
    if rows != m["dataset"]["tiles"]:
        problems.append(f"{rows} rows, manifest says {m['dataset']['tiles']}")
    if sum(p["tiles"] for p in m["projects"].values()) != rows:
        problems.append("project tile counts do not add up")
    return problems


# ---------------------------------------------------------------- reading


class Tile(NamedTuple):
    image: np.ndarray  # HWC uint8 RGB
    buildings: list[Building]
    meta: TileMeta
    split: str
    encoded: bytes  # the image as stored


class Dataset:
    """One dataset version, read from a local folder or from the hub at a tag, branch or commit."""

    def __init__(self, root: Path | None = None, repo: str | None = None, revision: str | None = None):
        if (root is None) == (repo is None):
            raise ValueError("give a local folder or a hub repo, not both")
        self.root, self.repo, self.revision = root, repo, revision
        self.manifest = json.loads(self.file("manifest.json").read_text())
        self.version: int = self.manifest["dataset"]["version"]
        self.projects: dict[int, dict[str, Any]] = {int(k): v for k, v in self.manifest["projects"].items()}
        self.files: list[dict[str, Any]] = self.manifest["tile_files"]
        self._starts = np.cumsum([0] + [f["rows"] for f in self.files])
        self._keys: pa.Table | None = None
        self._open: tuple[int, int, dict[str, list]] | None = None  # (file, row group) held for sequential reads

    def file(self, relative: str) -> Path:
        if self.root is not None:
            return self.root / relative
        assert self.repo is not None
        return Path(hf_hub_download(self.repo, relative, repo_type="dataset", revision=self.revision))

    def __len__(self) -> int:
        return int(self._starts[-1])

    @property
    def keys(self) -> pa.Table:
        """project_id, tile_x, tile_y and split of every tile, in file order (which is key order)."""
        if self._keys is None:
            # the split is the file's, from the manifest: the files on the hub have no split column (the card maps files to splits)
            tables = [pq.read_table(self.file(f["path"]), columns=list(KEY)) for f in self.files]
            self._keys = pa.concat_tables(
                [t.append_column("split", pa.array([f["split"]] * len(t), pa.string())) for t, f in zip(tables, self.files, strict=True)]
            )
        return self._keys

    def split_rows(self, split: str) -> np.ndarray:
        """Global row numbers of the tiles in `split`."""
        return np.flatnonzero(np.asarray(self.keys.column("split").to_pylist()) == split)

    def _group(self, row: int) -> tuple[dict[str, list], int]:
        """The row group holding global row `row` (all columns, as Python lists) and the row's offset within it."""
        file = int(np.searchsorted(self._starts, row, side="right")) - 1
        local = row - int(self._starts[file])
        pf = pq.ParquetFile(self.file(self.files[file]["path"]))
        group = 0
        for g in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if local < n:
                break
            local, group = local - n, group + 1
        if self._open is None or self._open[:2] != (file, group):
            self._open = (file, group, pf.read_row_group(group).to_pydict())
        return self._open[2], local

    def rows_by_file(self, rows: Iterable[int]) -> list[tuple[int, list[int]]]:
        """`rows` (global row numbers, ascending) grouped by the tile file that holds them: (file index, its rows)."""
        grouped: dict[int, list[int]] = {}
        for row in rows:
            grouped.setdefault(int(np.searchsorted(self._starts, row, side="right")) - 1, []).append(int(row))
        return sorted(grouped.items())

    def rows(self, rows: Iterable[int]) -> Iterator[dict[str, Any]]:
        """The stored rows at global row numbers `rows`, in that order, with the image as its encoded bytes."""
        for row in rows:
            group, i = self._group(row)
            out = {name: values[i] for name, values in group.items()}
            out.setdefault("split", self.files[int(np.searchsorted(self._starts, row, side="right")) - 1]["split"])
            out["image"] = out["image"]["bytes"]
            yield out

    def tiles(self, rows: Iterable[int]) -> Iterator[Tile]:
        """The tiles at global row numbers `rows`, in that order. Ascending rows read each row group once."""
        for row in self.rows(rows):
            with Image.open(io.BytesIO(row["image"])) as im:
                image = np.asarray(im.convert("RGB"))
            meta = TileMeta(row["project_id"], row["tile_x"], row["tile_y"], image.shape[1], image.shape[0])
            yield Tile(image, from_pieces(row["labels"]), meta, row["split"], row["image"])


def open_dataset(source: str | None = None) -> Dataset:
    """`source` is a local folder, `hub:<repo>@<revision>`, or None for the pinned dataset."""
    from inference.model import DATASET_REPO, DATASET_REVISION

    if source is None:
        return Dataset(repo=DATASET_REPO, revision=DATASET_REVISION)
    if source.startswith("hub:"):
        repo, _, revision = source[4:].partition("@")
        return Dataset(repo=repo, revision=revision or None)
    return Dataset(root=Path(source))
