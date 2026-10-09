"""The dataset layout: a `manifest.json` and tile files sorted by tile key.

    manifest.json              dataset version, projects, and the tile files with their row counts and key ranges
    tiles/part-XXXXX.parquet   one row per tile: project_id, tile_x, tile_y, split, image, image_format, labels

A tile is identified by its key (project_id, tile_x, tile_y): the z19 tile name repeats across projects, so the project
is part of it. A project is one manifest entry plus a `project_id` on its tiles; its name, country and imagery URL are
not repeated on every row. `labels` lists the buildings on the tile, each cut to the tile exactly (a building that spans
several tiles is one piece per tile, all with the same `osm_id`); `is_clipped` marks the pieces the tile border cut.

Files are sorted by key, with `ROW_GROUP` rows per row group and a page index, so a viewer can read one tile from a
remote file with a couple of range requests (see `check_version`).
"""

import io
import json
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import hf_hub_download
from PIL import Image
from shapely.geometry import box, mapping, shape

from pipeline.base import GeoJSON, TileMeta
from pipeline.tile import tile_bounds

SPLITS = ("train", "validation", "test")
KEY = ("project_id", "tile_x", "tile_y")
ROW_GROUP = 1000  # about 17 MB of images
PART_ROWS = 8000  # rows per file, a multiple of ROW_GROUP
PAGE_BYTES = 256 * 1024  # a data page holds about fifteen tiles, so one tile is read as a page, not a row group
CLIP_TOLERANCE = 1e-9  # degrees; the source cut buildings to the tile exactly, give or take float noise

BUILDING = pa.struct([("osm_id", pa.int64()), ("geometry", pa.binary()), ("is_clipped", pa.bool_())])
SCHEMA = pa.schema(
    [
        ("project_id", pa.int32()),
        ("tile_x", pa.int32()),
        ("tile_y", pa.int32()),
        ("split", pa.string()),
        ("image", pa.binary()),
        ("image_format", pa.string()),
        ("labels", pa.list_(BUILDING)),
    ]
)


# ---------------------------------------------------------------- tiles


def image_format(data: bytes) -> str:
    """Sniffed from the bytes: the files are all named .tif, whatever they hold."""
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    raise ValueError(f"unknown image format {data[:8]!r}")


# ---------------------------------------------------------------- buildings


def _polygonal(g: shapely.Geometry) -> shapely.Geometry | None:
    parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)


def clip_to_tile(g: shapely.Geometry, x: int, y: int) -> shapely.Geometry | None:
    """The part of `g` inside tile (x, y), unchanged when it already lies inside. None when nothing is left."""
    west, south, east, north = tile_bounds(x, y)
    minx, miny, maxx, maxy = g.bounds
    t = CLIP_TOLERANCE
    if minx >= west - t and miny >= south - t and maxx <= east + t and maxy <= north + t:
        return g
    return _polygonal(g.intersection(box(west, south, east, north)))


def _touches_border(g: shapely.Geometry, x: int, y: int) -> bool:
    west, south, east, north = tile_bounds(x, y)
    c = shapely.get_coordinates(g)
    t = CLIP_TOLERANCE
    return bool(
        (np.abs(c[:, 0] - west) < t).any()
        or (np.abs(c[:, 0] - east) < t).any()
        or (np.abs(c[:, 1] - south) < t).any()
        or (np.abs(c[:, 1] - north) < t).any()
    )


def buildings_from_geojson(geojson: GeoJSON, x: int, y: int) -> list[dict[str, Any]]:
    """A tile's label GeoJSON (lon/lat) as building pieces cut to the tile. Only `osm_id` is kept of the properties."""
    out = []
    for f in geojson["features"]:
        if not f.get("geometry"):
            continue
        g = clip_to_tile(shape(f["geometry"]), x, y)
        if g is None:
            continue
        out.append({"osm_id": int(f["properties"]["osm_id"]), "geometry": shapely.to_wkb(g), "is_clipped": _touches_border(g, x, y)})
    return out


def geojson_from_buildings(buildings: list[dict[str, Any]]) -> GeoJSON:
    """The steps' view of a tile's labels: a GeoJSON FeatureCollection with an `osm_id` on each feature."""
    features = [
        {"type": "Feature", "properties": {"osm_id": b["osm_id"]}, "geometry": mapping(shapely.from_wkb(b["geometry"]))}
        for b in buildings
    ]
    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------- writing


def build_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Rows with the columns of SCHEMA, sorted by tile key."""
    return pa.Table.from_pylist(rows, schema=SCHEMA).sort_by([(k, "ascending") for k in KEY])


def project_entry(name: str, country: str, organisation: str, imagery_url: str) -> dict[str, Any]:
    return {"name": name.strip(), "country": country, "organisation": organisation, "imagery_url": imagery_url, "tiles": 0, "bbox": None}


def add_tile_to_project(project: dict[str, Any], x: int, y: int) -> None:
    """Count a tile for its project and widen the project's bounding box (west, south, east, north) to include it."""
    west, south, east, north = tile_bounds(x, y)
    project["tiles"] += 1
    b = project["bbox"] or [west, south, east, north]
    project["bbox"] = [min(b[0], west), min(b[1], south), max(b[2], east), max(b[3], north)]


def write_version(
    table: pa.Table,
    projects: dict[int, dict[str, Any]],
    out: Path,
    *,
    version: int,
    label: str,
    repo: str,
    commit: str | None = None,
    derived_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `table` (sorted by tile key) as tile files plus a manifest in `out`; returns the manifest."""
    out = Path(out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    for old in (out / "tiles").glob("part-*.parquet"):
        old.unlink()
    files = []
    for i, start in enumerate(range(0, len(table), PART_ROWS)):
        chunk = table.slice(start, PART_ROWS)
        path = f"tiles/part-{i:05d}.parquet"
        # JPEG does not compress and the buildings are small, so nothing is compressed: a read is a copy, not a decode.
        # write_batch_size is how often the page size is checked; the default of 1024 rows would allow a 17 MB page
        pq.write_table(
            chunk,
            out / path,
            row_group_size=ROW_GROUP,
            compression="none",
            use_dictionary=["split", "image_format"],
            write_page_index=True,
            data_page_size=PAGE_BYTES,
            write_batch_size=16,
        )
        first, last = chunk.slice(0, 1).to_pylist()[0], chunk.slice(len(chunk) - 1, 1).to_pylist()[0]
        files.append({"path": path, "rows": len(chunk), "first": [first[k] for k in KEY], "last": [last[k] for k in KEY]})
    manifest: dict[str, Any] = {
        "format": 2,
        "dataset": {
            "version": version,
            "label": label,
            "repo": repo,
            "revision": f"v{version}",
            "commit": commit,
            "tiles": len(table),
            **({"derived_from": derived_from} if derived_from else {}),
        },
        "projects": {str(k): v for k, v in sorted(projects.items(), key=lambda kv: -kv[1]["tiles"])},
        "tile_files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def check_version(out: Path) -> list[str]:
    """What a viewer relies on: sorted keys without duplicates, row groups of the planned size, a page index on the
    image column, and a manifest that agrees with the files. Returns the problems found."""
    out = Path(out)
    m = json.loads((out / "manifest.json").read_text())
    problems: list[str] = []
    previous, rows = None, 0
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
        if keys != sorted(keys) or len(set(keys)) != len(keys):
            problems.append(f"{f['path']}: tile keys are not sorted and unique")
        if previous is not None and keys[0] <= previous:
            problems.append(f"{f['path']}: overlaps the previous file")
        previous = keys[-1]
    if rows != m["dataset"]["tiles"]:
        problems.append(f"{rows} rows, manifest says {m['dataset']['tiles']}")
    if sum(p["tiles"] for p in m["projects"].values()) != rows:
        problems.append("project tile counts do not add up")
    return problems


# ---------------------------------------------------------------- reading


@dataclass(frozen=True)
class Tile:
    image: np.ndarray  # HWC uint8 RGB
    buildings: list[dict[str, Any]]
    meta: TileMeta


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
            cols = [*KEY, "split"]
            self._keys = pa.concat_tables([pq.read_table(self.file(f["path"]), columns=cols) for f in self.files])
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

    def rows(self, rows: Iterable[int]) -> Iterator[dict[str, Any]]:
        """The stored rows at global row numbers `rows`, in that order, with the image still encoded."""
        for row in rows:
            group, i = self._group(row)
            yield {name: values[i] for name, values in group.items()}

    def tiles(self, rows: Iterable[int]) -> Iterator[Tile]:
        """The tiles at global row numbers `rows`, in that order. Ascending rows read each row group once."""
        for row in self.rows(rows):
            with Image.open(io.BytesIO(row["image"])) as im:
                image = np.asarray(im.convert("RGB"))
            meta = TileMeta(row["project_id"], row["tile_x"], row["tile_y"], image.shape[1], image.shape[0])
            yield Tile(image, row["labels"], meta)


def open_dataset(source: str | None = None) -> Dataset:
    """`source` is a local folder, `hub:<repo>@<revision>`, or None for the pinned dataset."""
    from inference.model import DATASET_REPO, DATASET_REVISION

    if source is None:
        return Dataset(repo=DATASET_REPO, revision=DATASET_REVISION)
    if source.startswith("hub:"):
        repo, _, revision = source[4:].partition("@")
        return Dataset(repo=repo, revision=revision or None)
    return Dataset(root=Path(source))
