"""Sharper images of the tiles of a dataset, for the training's windows.

The dataset's tiles are z19, 256 px, about 0.3 m per pixel. Most projects were flown by drone at 3 to 10 cm per pixel, so
their imagery shows more at z20 (0.15 m per pixel), which is the scale the model works at when a tile is scaled up to 512 px.
`build-context` fetches that imagery from the projects' COGs through titiler, or from their own tile servers (a TMS that has the zoom): for each
tile of the dataset its four z20 tiles, put together as one 512 px image. Projects whose imagery is no sharper than the dataset's
tiles have nothing to add and are left out.

    uv run build-context --dataset outputs/v0.2-no-mexico-hurricane --out outputs/context

The output is a dataset in the layout of the tiles, read by the training with `--context`:

    tiles/train-<project_id>.parquet   one file per project: project_id, tile_x, tile_y, image (a 512 px JPEG)
    manifest.json                      the zoom, and for each project its imagery and how many tiles it has

A project is finished when its file is there, so a run that is stopped goes on where it was.
"""

import argparse
import http.client
import json
import logging
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.base import TileMeta, metres_per_px
from pipeline.layout import Dataset, open_dataset
from pipeline.tile import tile_x, tile_y

log = logging.getLogger(__name__)

# the project's COG, which tiles.openaerialmap.org redirects to
OAM = re.compile(r"^https://tiles\.openaerialmap\.org/(.+)/\{z\}/\{x\}/\{y\}$")
COG = "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/{}.tif"
TITILER = "https://titiler.hotosm.org/cog"
MAX_DRONE_ZOOM = 22  # 3.7 cm/px at the equator

ZOOM = 20  # the sharpest zoom that is fetched
WORKERS = 8  # requests at a time
TILE = 256  # px of a titiler tile
ATTEMPTS = 5  # of one request; the waits between them are 1, 2, 4 and 8 s
RETRY = {408, 425, 429}  # the HTTP codes besides 5xx that mean "try again": a timeout, too early, too many requests
JPEG_QUALITY = 90

IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
SCHEMA = pa.schema([("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("image", IMAGE)])

type Fetch = Callable[[str], bytes | None]  # the bytes of the image at a URL, None where titiler has no tile (outside the imagery)


def native_resolution(cog: str) -> float:
    """The metres per pixel of a COG, as titiler reads it; raises OSError when titiler can't be reached."""
    with urllib.request.urlopen(f"{TITILER}/info?url={cog}", timeout=30) as res:
        info = json.load(res)
    west, south, east, north = info["bounds"]
    native: float = (east - west) / info["width"]
    if "4326" in str(info.get("crs")):  # degrees
        native *= 111_320 * math.cos(math.radians((south + north) / 2))
    return native


def drone_zoom(native: float, metres_per_px_z19: float) -> int:
    """The zoom (19..22) whose tiles match imagery of `native` m/px: 19 when it is no sharper than the dataset's tiles."""
    return 19 + max(0, min(MAX_DRONE_ZOOM - 19, round(math.log2(metres_per_px_z19 / native))))


def fetch_url(url: str) -> bytes | None:
    """GET `url`, tried ATTEMPTS times with waits in between; None when the server says there is no tile."""
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "dataset-hot/1.0"}), timeout=60
            ) as response:  # some tile servers refuse the default one
                return None if response.status == 204 else response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if not (error.code >= 500 or error.code in RETRY) or attempt == ATTEMPTS - 1:
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):  # incl. a body that stops short
            if attempt == ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def tile_url(template: str, zoom: int, x: int, y: int) -> str:
    """The URL of a tile from a template with {z}, {x} and {y} (or {-y}, counted from the south)."""
    return template.replace("{z}", str(zoom)).replace("{x}", str(x)).replace("{-y}", str(2**zoom - 1 - y)).replace("{y}", str(y))


def decode(data: bytes | None) -> np.ndarray:
    """A titiler tile as (TILE, TILE, 3) uint8 BGR; black when there is none, as the dataset's tiles are where there is no imagery."""
    if data is None:
        return np.zeros((TILE, TILE, 3), np.uint8)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (TILE, TILE):
        raise ValueError("titiler sent something that is not a 256 px image")
    return image


def sharp_image(template: str, x: int, y: int, fetch: Fetch, zoom: int = ZOOM) -> bytes | None:
    """The JPEG of the z19 tile (x, y) from the imagery at `zoom`: its 2^(zoom - 19) squared tiles side by side.
    None when the imagery has none of them, so that the tile's stored image is used instead of a black one."""
    n = 2 ** (zoom - 19)
    parts = [[fetch(tile_url(template, zoom, x * n + i, y * n + j)) for i in range(n)] for j in range(n)]
    if all(part is None for row in parts for part in row):
        return None
    image = np.concatenate([np.concatenate([decode(part) for part in row], 1) for row in parts], 0)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def write_project(path: Path, project_id: int, tiles: Sequence[tuple[int, int]], template: str, fetch: Fetch, workers: int) -> int:
    """The sharp images of `tiles` of a project in a parquet file, written whole or not at all; the tiles that have one."""

    def one(tile: tuple[int, int]) -> bytes | None:
        return sharp_image(template, tile[0], tile[1], fetch)

    with ThreadPoolExecutor(workers) as pool:
        images = list(pool.map(one, tiles))
    have = [(tile, image) for tile, image in zip(tiles, images, strict=True) if image is not None]
    columns: dict[str, list[object]] = {  # converted to the types of SCHEMA by pyarrow
        "project_id": [project_id] * len(have),
        "tile_x": [x for (x, _), _ in have],
        "tile_y": [y for (_, y), _ in have],
        "image": [{"bytes": image, "path": None} for _, image in have],
    }
    table = pa.table(columns, schema=SCHEMA)
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, row_group_size=256)
    os.replace(temporary, path)
    return len(have)


class ProjectImagery(TypedDict):
    name: str
    imagery_url: str
    metres_per_px: float
    zoom: int
    tiles: int


class Manifest(TypedDict):
    zoom: int
    splits: list[str]
    projects: dict[str, ProjectImagery]
    failed: dict[str, str]


def text(project: Mapping[str, object], key: str) -> str:
    """A string field of a project of the dataset's manifest."""
    value = project[key]
    if not isinstance(value, str):
        raise TypeError(f"the project's {key} is {value!r}, not a string")
    return value


def cog_of(project: Mapping[str, object]) -> str | None:
    """The COG of a project's imagery, from its OpenAerialMap URL."""
    match = OAM.match(text(project, "imagery_url"))
    return None if match is None else COG.format(match.group(1))


def template_of(project: Mapping[str, object]) -> str | None:
    """The URL template to fetch a project's sharp tiles from: titiler for imagery on OpenAerialMap, otherwise the project's own tile
    server (its imagery URL), which may have no zoom beyond the dataset's: `build` finds out."""
    cog = cog_of(project)
    if cog is not None:
        return f"{TITILER}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x.jpeg?url={cog}"
    url = text(project, "imagery_url")
    return url if re.match(r"^https?://.*\{z\}.*\{x\}.*\{-?y\}", url) else None


def zoom_of(project_id: int, project: Mapping[str, object], cog: str, zoom: int) -> tuple[int, float]:
    """The zoom to fetch for a project (at most `zoom`; 19 when its imagery is no sharper than the tiles) and its metres per pixel."""
    native = native_resolution(cog)
    return min(drone_zoom(native, metres_at_19(project_id, project)), zoom), native


def metres_at_19(project_id: int, project: Mapping[str, object]) -> float:
    """The metres per pixel of a z19 tile in the middle of a project."""
    match project["bbox"]:
        case [int() | float() as west, int() | float() as south, int() | float() as east, int() | float() as north]:
            pass
        case bbox:
            raise TypeError(f"the project's bbox is {bbox!r}, not four numbers")
    return metres_per_px(TileMeta(project_id, tile_x((west + east) / 2), tile_y((south + north) / 2), TILE, TILE))[0]


def tiles_by_project(ds: Dataset, splits: Sequence[str]) -> dict[int, list[tuple[int, int]]]:
    """The (tile_x, tile_y) of the tiles of `splits`, by project."""
    rows = np.concatenate([ds.split_rows(split) for split in splits])
    keys = ds.keys.take(np.sort(rows).tolist()).to_pydict()
    tiles: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for project, x, y in zip(keys["project_id"], keys["tile_x"], keys["tile_y"], strict=True):
        tiles[int(project)].append((int(x), int(y)))
    return dict(tiles)


def read_manifest(out: Path, zoom: int, splits: Sequence[str]) -> Manifest:
    """The manifest of an earlier run in `out`, which this run adds to, or a new one."""
    path = out / "manifest.json"
    if not path.exists():
        return {"zoom": zoom, "splits": list(splits), "projects": {}, "failed": {}}
    manifest: Manifest = json.loads(path.read_text())
    if manifest["zoom"] != zoom or manifest["splits"] != list(splits):
        raise ValueError(f"{out} was made for zoom {manifest['zoom']} and the splits {manifest['splits']}; use another folder")
    return manifest


def build(
    ds: Dataset, out: Path, splits: Sequence[str], zoom: int, workers: int, only: Sequence[int] | None, fetch: Fetch = fetch_url
) -> Manifest:
    """Write the sharp images of the tiles of `ds` in `splits` to `out`, and return the manifest.

    A project that fails (titiler cannot be asked about it, or keeps refusing) is noted in the manifest and the next one is
    done; running again does the ones that are not finished.
    """
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    by_project = tiles_by_project(ds, splits)
    manifest = read_manifest(out, zoom, splits)
    for number, (project_id, tiles) in enumerate(sorted(by_project.items(), key=lambda item: len(item[1])), 1):
        if only and project_id not in only:
            continue
        info = ds.projects[project_id]
        template = template_of(info)
        label = f"[{number}/{len(by_project)}] {project_id} {text(info, 'name')[:44]}"
        if template is None:
            log.info("%s: no tile server to ask, skipped", label)
            continue
        path = out / "tiles" / f"train-{project_id:05d}.parquet"
        try:
            cog = cog_of(info)
            if cog is not None:
                project_zoom, native = zoom_of(project_id, info, cog, zoom)
            else:  # a tile server does not say how sharp its imagery is: take the zoom asked for, and see whether it has tiles there
                project_zoom, native = zoom, metres_at_19(project_id, info) / 2 ** (zoom - 19)
            if project_zoom <= 19:
                log.info("%s: the imagery (%.2f m/px) is no sharper than the tiles, skipped", label, native)
                continue
            if path.exists():
                log.info("%s: done already", label)
                continue
            started = time.time()
            kept = write_project(path, project_id, tiles, template, fetch, workers)
            if kept == 0:
                path.unlink()
                log.info("%s: the imagery has no tiles at z%d, skipped", label, project_zoom)
                continue
        except (OSError, http.client.HTTPException, ValueError) as error:
            log.warning("%s: failed, %s: %s", label, type(error).__name__, error)
            manifest["failed"][str(project_id)] = f"{type(error).__name__}: {error}"
            continue
        manifest["failed"].pop(str(project_id), None)
        manifest["projects"][str(project_id)] = {
            "name": text(info, "name"),
            "imagery_url": text(info, "imagery_url"),
            "metres_per_px": native,
            "zoom": project_zoom,
            "tiles": kept,
        }
        log.info("%s: %d of %d tiles at z%d in %.0f s", label, kept, len(tiles), project_zoom, time.time() - started)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    write_card(out, manifest)
    return manifest


def write_card(out: Path, manifest: Manifest) -> None:
    """README.md: what the folder is, for the day it is uploaded to the hub."""
    projects = manifest["projects"]
    lines = [
        "---",
        "license:",
        "- cc-by-4.0",
        "- odbl",
        "task_categories:",
        "- image-segmentation",
        "pretty_name: HOT Building Segmentation, sharper tiles",
        "---",
        "",
        "# Sharper images of the HOT building tiles",
        "",
        f"For each tile of the {', '.join(manifest['splits'])} split of a version of `LundAISociety/hot-building-segmentation` whose project was flown by",
        f"drone, the same z19 tile from the project's imagery at z{manifest['zoom']} (twice as sharp), as one 512 px JPEG, made by `build-context`.",
        "A tile that the imagery does not reach is not here. Training reads it with `--context` and looks tiles up by their key.",
        "",
        "- `tiles/train-<project_id>.parquet`: `project_id`, `tile_x`, `tile_y` and `image`.",
        "- `manifest.json`: the zoom, and for each project its imagery, its metres per pixel and its tile count.",
        "",
        f"{len(projects)} projects, {sum(p['tiles'] for p in projects.values()):,} tiles.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="a dataset version: a folder or hub:<repo>@<revision>")
    parser.add_argument("--out", type=Path, default=Path("outputs/context"))
    parser.add_argument(
        "--splits", nargs="+", default=["train"], help="the splits to make images for (the training looks at its own split only)"
    )
    parser.add_argument("--projects", nargs="+", type=int, help="only these projects")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    manifest = build(open_dataset(args.dataset), args.out, args.splits, ZOOM, WORKERS, args.projects)
    print(f"{len(manifest['projects'])} projects with sharper imagery in {args.out}, {len(manifest['failed'])} failed")
    sys.exit(1 if manifest["failed"] else 0)


if __name__ == "__main__":
    main()
