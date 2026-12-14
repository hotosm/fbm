"""The dataset layout: a `manifest.json` and tile files, one set per split, sorted by tile key.

    manifest.json                  dataset version, projects, and the tile files with their split, row count and key range
    tiles/<split>-XXXXX.parquet    one row per tile: project_id, tile_x, tile_y, image, labels

A tile is identified by its key (project_id, tile_x, tile_y): the z19 tile name repeats across projects, so the project
is part of it. A project is one manifest entry plus a `project_id` on its tiles; its name, country and imagery URL are
not repeated on every row. `labels` lists the buildings on the tile, each cut to the tile exactly (a building that spans
several tiles is one piece per tile, all with the same `osm_id`); `is_clipped` marks the pieces the tile border cut.

The split of a tile is the one its file is named for and the manifest lists (`train`, `validation`, `test`); the Hugging
Face dataset card maps the files to splits the same way, so rows carry no split of their own. Within a
split the files are sorted by key, with `ROW_GROUP` rows per row group and a page index, so a viewer can read one tile from a
remote file with a couple of range requests (see `check_version`).
"""

import io
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from huggingface_hub import (
    hf_hub_download,  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
)
from numpy.typing import NDArray
from PIL import Image
from shapely import wkb
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, TileMeta
from pipeline.tile import tile_bounds

# The dataset the pipeline reads. Versions are named v0.0, v0.1, v0.2, ... and each is that tag of this repo
# (`upload-dataset`), so switching versions only means changing DATASET_REVISION.
DATASET_REPO = "LundAISociety/hot-building-segmentation"
DATASET_REVISION = "v0.0"  # the original hotosm/vhr-building-segmentation data

SPLITS = ("train", "validation", "test")
KEY = ("project_id", "tile_x", "tile_y")
ROW_GROUP = 1000  # about 17 MB of images
PART_ROWS = 8000  # rows per file, a multiple of ROW_GROUP
PAGE_BYTES = 256 * 1024  # a data page holds about fifteen tiles, so one tile is read as a page, not a row group
CLIP_TOLERANCE = 1e-9  # degrees; the source cut buildings to the tile exactly, give or take float noise


# ---------------------------------------------------------------- types of what is stored


class Piece(TypedDict):
    """A building cut to a tile, as stored in `labels`."""

    osm_id: int
    geometry: bytes  # WKB
    is_clipped: bool


class StoredImage(TypedDict):
    bytes: bytes
    path: str | None


class KeyRow(TypedDict):
    project_id: int
    tile_x: int
    tile_y: int


class LabelsRow(KeyRow):
    labels: list[Piece]


class TileInput(LabelsRow):
    """A tile as `build_table` takes it: the image is the encoded bytes."""

    image: bytes


class StoredRow(LabelsRow):
    """A tile as `Dataset.rows` gives it."""

    image: bytes
    split: str


class TileColumns(TypedDict):
    """The columns of a tile file or one of its row groups, as Python lists."""

    project_id: list[int]
    tile_x: list[int]
    tile_y: list[int]
    image: list[StoredImage]
    labels: list[list[Piece]]


class DerivedFrom(TypedDict):
    version: float
    steps: list[str]


class ProjectEntry(TypedDict):
    name: str
    country: str
    organisation: str
    imagery_url: str
    tiles: int
    bbox: list[float] | None  # west, south, east, north
    weight: float  # what training multiplies the loss of this project's samples by: 1 counts in full, less counts for less


class DatasetInfo(TypedDict):
    version: float
    label: str
    repo: str
    revision: str
    commit: str | None
    tiles: int
    derived_from: NotRequired[DerivedFrom]


class TileFileInfo(TypedDict):
    path: str
    split: str
    rows: int
    first: list[int]  # the key of the first and last row
    last: list[int]


class Manifest(TypedDict):
    format: int
    dataset: DatasetInfo
    projects: dict[str, ProjectEntry]
    tile_files: list[TileFileInfo]


BUILDING = pa.struct([("osm_id", pa.int64()), ("geometry", pa.binary()), ("is_clipped", pa.bool_())])
IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])  # what the Hugging Face `Image` feature is stored as
# tells the Hugging Face dataset viewer to show `image` as a picture
_HF_FEATURES = {
    "project_id": {"dtype": "int32", "_type": "Value"},
    "tile_x": {"dtype": "int32", "_type": "Value"},
    "tile_y": {"dtype": "int32", "_type": "Value"},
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
        ("image", IMAGE),
        ("labels", pa.list_(BUILDING)),
    ],
    metadata={b"huggingface": json.dumps({"info": {"features": _HF_FEATURES}}).encode()},
)


# ---------------------------------------------------------------- tiles


# ---------------------------------------------------------------- buildings


def polygonal(g: BaseGeometry) -> BaseGeometry | None:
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
    return polygonal(g.intersection(box(west, south, east, north)))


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


def to_pieces(buildings: Iterable[Building], x: int, y: int) -> list[Piece]:
    """Buildings as the stored pieces of tile (x, y): each cut to the tile, with its WKB and whether the border cut it."""
    out: list[Piece] = []
    for b in buildings:
        g = clip_to_tile(b.geometry, x, y)
        if g is not None:
            out.append({"osm_id": b.osm_id, "geometry": shapely.to_wkb(g), "is_clipped": _touches_border(g, x, y)})
    return out


def from_pieces(pieces: Iterable[Piece]) -> list[Building]:
    return [Building(p["osm_id"], wkb.loads(p["geometry"])) for p in pieces]


# ---------------------------------------------------------------- writing


def build_table(rows: Sequence[TileInput]) -> pa.Table:
    """Rows with the columns of SCHEMA (`image` as the encoded bytes), sorted by tile key."""
    stored = [{**r, "image": StoredImage(bytes=r["image"], path=None)} for r in rows]
    return pa.Table.from_pylist(stored, schema=SCHEMA).sort_by([(k, "ascending") for k in KEY])


def project_entry(name: str, country: str, organisation: str, imagery_url: str, weight: float = 1.0) -> ProjectEntry:
    return {
        "name": name.strip(),
        "country": country,
        "organisation": organisation,
        "imagery_url": imagery_url,
        "tiles": 0,
        "bbox": None,
        "weight": weight,
    }


def add_tile_to_project(project: ProjectEntry, x: int, y: int) -> None:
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
        write_page_index=True,
        data_page_size=PAGE_BYTES,
        write_batch_size=16,
    )


def write_manifest(
    out: Path,
    projects: Mapping[int, ProjectEntry],
    *,
    version: float,
    label: str,
    repo: str,
    commit: str | None = None,
    derived_from: DerivedFrom | None = None,
    tag: str | None = None,
) -> Manifest:
    """Write `out/manifest.json` for the tile files in `out/tiles` (named `<split>-<n>.parquet`); returns the manifest. `tag` is the hub tag of the
    version when it is not `v<version>` (a patch of a version has the number of the version, and a tag of its own)."""
    files: list[TileFileInfo] = []
    for split in SPLITS:
        for path in sorted((out / "tiles").glob(f"{split}-*.parquet")):
            keys = pq.read_table(path, columns=list(KEY))
            rows = [keys.slice(i, 1).to_pylist()[0] for i in (0, len(keys) - 1)]
            files.append(
                {
                    "path": f"tiles/{path.name}",
                    "split": split,
                    "rows": len(keys),
                    "first": [rows[0][k] for k in KEY],
                    "last": [rows[1][k] for k in KEY],
                }
            )
    dataset: DatasetInfo = {
        "version": version,
        "label": label,
        "repo": repo,
        "revision": tag or f"v{version}",
        "commit": commit,
        "tiles": sum(f["rows"] for f in files),
    }
    if derived_from:
        dataset["derived_from"] = derived_from
    manifest: Manifest = {
        "format": 2,
        "dataset": dataset,
        "projects": {str(k): v for k, v in sorted(projects.items(), key=lambda kv: -kv[1]["tiles"])},
        "tile_files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def write_version(
    tables: Mapping[str, pa.Table],
    projects: Mapping[int, ProjectEntry],
    out: Path,
    *,
    version: float,
    label: str,
    repo: str,
    commit: str | None = None,
    derived_from: DerivedFrom | None = None,
) -> Manifest:
    """Write the tables of each split (sorted by tile key) as tile files of at most PART_ROWS rows, plus a manifest, in `out`."""
    out = Path(out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    for old in (out / "tiles").glob("*.parquet"):
        old.unlink()
    for split, table in tables.items():
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        for i, start in enumerate(range(0, len(table), PART_ROWS)):
            write_part(table.slice(start, PART_ROWS), out / "tiles" / f"{split}-{i:05d}.parquet")
    manifest = write_manifest(out, projects, version=version, label=label, repo=repo, commit=commit, derived_from=derived_from)
    return manifest


def check_version(out: Path) -> list[str]:
    """What a viewer relies on: keys sorted within a split and unique in the version,
    row groups of the planned size, a page index on the image column, and a manifest that agrees with the files.
    Returns the problems found."""
    out = Path(out)
    m: Manifest = json.loads((out / "manifest.json").read_text())
    problems: list[str] = []
    previous: dict[str, tuple[int, ...]] = {}
    seen: set[tuple[int, ...]] = set()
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
        if f["split"] in previous and keys[0] <= previous[f["split"]]:
            problems.append(f"{f['path']}: overlaps the previous {f['split']} file")
        previous[f["split"]] = keys[-1]
        if b"huggingface" not in (pf.schema_arrow.metadata or {}):
            problems.append(f"{f['path']}: no Hugging Face features, so the viewer would not show the images")
    if rows != m["dataset"]["tiles"]:
        problems.append(f"{rows} rows, manifest says {m['dataset']['tiles']}")
    if sum(p["tiles"] for p in m["projects"].values()) != rows:
        problems.append("project tile counts do not add up")
    if unweighted := [k for k, p in m["projects"].items() if not p.get("weight", 0) > 0]:
        problems.append(f"projects without a positive weight: {unweighted}")
    return problems


# ---------------------------------------------------------------- reading


class Tile(NamedTuple):
    image: NDArray[np.uint8]  # HWC uint8 RGB
    buildings: list[Building]
    meta: TileMeta


class Dataset:
    """One dataset version, read from a local folder or from the hub at a tag, branch or commit."""

    def __init__(self, root: Path | None = None, repo: str | None = None, revision: str | None = None):
        if (root is None) == (repo is None):
            raise ValueError("give a local folder or a hub repo, not both")
        self.root, self.repo, self.revision = root, repo, revision
        self._paths: dict[str, Path] = {}  # hub files already resolved: each download call asks the hub where a tag points
        self.manifest: Manifest = json.loads(self.file("manifest.json").read_text())
        self.version: float = self.manifest["dataset"]["version"]
        self.projects: dict[int, ProjectEntry] = {int(k): v for k, v in self.manifest["projects"].items()}
        self.files: list[TileFileInfo] = self.manifest["tile_files"]
        self.starts: NDArray[np.int64] = np.cumsum([0] + [f["rows"] for f in self.files])
        self._keys: pa.Table | None = None
        self._open: tuple[int, int, TileColumns] | None = None  # (file, row group) held for sequential reads

    def file(self, relative: str) -> Path:
        if self.root is not None:
            return self.root / relative
        assert self.repo is not None
        if relative not in self._paths:
            self._paths[relative] = Path(hf_hub_download(self.repo, relative, repo_type="dataset", revision=self.revision))
        return self._paths[relative]

    def __len__(self) -> int:
        return int(self.starts[-1])

    @property
    def keys(self) -> pa.Table:
        """project_id, tile_x, tile_y of every tile, in file order (key order within each split)."""
        if self._keys is None:
            keys = pa.concat_tables([pq.read_table(self.file(f["path"]), columns=list(KEY)) for f in self.files])
            self._keys = keys
        return self._keys

    def split_rows(self, split: str) -> NDArray[np.int64]:
        """Global row numbers of the tiles in `split`."""
        spans: list[NDArray[np.int64]] = [
            np.arange(self.starts[i], self.starts[i + 1]) for i, f in enumerate(self.files) if f["split"] == split
        ]
        return np.concatenate(spans or [np.empty(0, dtype=int)])

    def _group(self, row: int) -> tuple[TileColumns, int, int]:
        """The row group holding global row `row` (all columns, as Python lists), the row's offset within it, and the file."""
        file = int(np.searchsorted(self.starts, row, side="right")) - 1
        local = row - int(self.starts[file])
        pf = pq.ParquetFile(self.file(self.files[file]["path"]))
        group = 0
        for g in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if local < n:
                break
            local, group = local - n, group + 1
        if self._open is None or self._open[:2] != (file, group):
            cols = pf.read_row_group(group).to_pydict()
            self._open = (
                file,
                group,
                TileColumns(
                    project_id=cols["project_id"], tile_x=cols["tile_x"], tile_y=cols["tile_y"], image=cols["image"], labels=cols["labels"]
                ),
            )
        return self._open[2], local, file

    def rows_by_file(self, rows: Iterable[int]) -> list[tuple[int, list[int]]]:
        """`rows` (global row numbers, ascending) grouped by the tile file that holds them: (file index, its rows)."""
        grouped: dict[int, list[int]] = {}
        for row in rows:
            grouped.setdefault(int(np.searchsorted(self.starts, row, side="right")) - 1, []).append(int(row))
        return sorted(grouped.items())

    def rows(self, rows: Iterable[int]) -> Iterator[StoredRow]:
        """The stored rows at global row numbers `rows`, in that order, with the image as its encoded bytes."""
        for row in rows:
            group, i, file = self._group(row)
            yield StoredRow(
                project_id=group["project_id"][i],
                tile_x=group["tile_x"][i],
                tile_y=group["tile_y"][i],
                image=group["image"][i]["bytes"],
                labels=group["labels"][i],
                split=self.files[file]["split"],  # from the manifest: rows carry no split
            )

    def tiles(self, rows: Iterable[int]) -> Iterator[Tile]:
        """The tiles at global row numbers `rows`, in that order. Ascending rows read each row group once."""
        for row in self.rows(rows):
            with Image.open(io.BytesIO(row["image"])) as im:
                image = np.asarray(im.convert("RGB"))
            meta = TileMeta(row["project_id"], row["tile_x"], row["tile_y"], image.shape[1], image.shape[0])
            yield Tile(image, from_pieces(row["labels"]), meta)


def open_dataset(source: str | None = None) -> Dataset:
    """`source` is a local folder, `hub:<repo>@<revision>`, or None for the pinned dataset."""
    if source is None:
        return Dataset(repo=DATASET_REPO, revision=DATASET_REVISION)
    if source.startswith("hub:"):
        repo, _, revision = source[4:].partition("@")
        return Dataset(repo=repo, revision=revision or None)
    return Dataset(root=Path(source))
