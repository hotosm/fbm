"""Sharper images of the tiles of a dataset, for the training's windows.

The dataset's tiles are z19, 256 px, about 0.3 m per pixel. Most projects were flown by drone at 3 to 10 cm per pixel, so
their imagery shows more at z20 (0.15 m per pixel), which is the scale the model works at when a tile is scaled up to 512 px.
`build-context` fetches that imagery from the projects' COGs through titiler (as `golden.tiles` does for the editor): for each
tile of the dataset its four z20 tiles, put together as one 512 px image. Projects whose imagery is no sharper than the dataset's
tiles have nothing to add and are left out.

    uv run build-context --dataset outputs/v0.2-no-mexico-hurricane --out outputs/context

The output is a dataset in the layout of the tiles, read by the training with `--context`:

    tiles/train-<project_id>.parquet   one file per project: project_id, tile_x, tile_y, image (a 512 px JPEG)
    manifest.json                      the zoom, and for each project its imagery and how many tiles it has

A project is finished when its file is there, so a run that is stopped goes on where it was.
"""

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from golden.tiles import COG, OAM, TITILER, drone_zoom, metres_per_px, native_resolution
from pipeline.base import TileMeta
from pipeline.layout import Dataset, open_dataset
from pipeline.tile import tile_x, tile_y

log = logging.getLogger(__name__)

ZOOM = 20  # the sharpest zoom that is fetched
TILE = 256  # px of a titiler tile
ATTEMPTS = 4
JPEG_QUALITY = 90
IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
SCHEMA = pa.schema([("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("image", IMAGE)])

type Fetch = Callable[[str], bytes | None]  # the bytes of the image at a URL, None where titiler has no tile (outside the imagery)


def fetch_url(url: str) -> bytes | None:
    """GET `url`, tried ATTEMPTS times with waits in between; None when the server says there is no tile."""
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return None if response.status == 204 else response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code < 500 or attempt == ATTEMPTS - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def tile_url(cog: str, zoom: int, x: int, y: int) -> str:
    return f"{TITILER}/tiles/WebMercatorQuad/{zoom}/{x}/{y}@1x.jpeg?url={cog}"


def decode(data: bytes | None) -> np.ndarray:
    """A titiler tile as (TILE, TILE, 3) uint8 BGR; black when there is none."""
    if data is None:
        return np.zeros((TILE, TILE, 3), np.uint8)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (TILE, TILE):
        raise ValueError("titiler sent something that is not a 256 px image")
    return image


def sharp_image(cog: str, x: int, y: int, fetch: Fetch, zoom: int = ZOOM) -> bytes:
    """The JPEG of the z19 tile (x, y) from the imagery at `zoom`: its 2^(zoom - 19) squared tiles side by side."""
    n = 2 ** (zoom - 19)
    rows = [np.concatenate([decode(fetch(tile_url(cog, zoom, x * n + i, y * n + j))) for i in range(n)], 1) for j in range(n)]
    return cv2.imencode(".jpg", np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()


def write_project(path: Path, project_id: int, tiles: Sequence[tuple[int, int]], cog: str, fetch: Fetch, workers: int) -> None:
    """The sharp images of `tiles` of a project in a parquet file, written whole or not at all."""
    with ThreadPoolExecutor(workers) as pool:
        images = list(pool.map(lambda tile: sharp_image(cog, tile[0], tile[1], fetch), tiles))
    table = pa.table(
        {
            "project_id": pa.array([project_id] * len(tiles), pa.int32()),
            "tile_x": pa.array([x for x, _ in tiles], pa.int32()),
            "tile_y": pa.array([y for _, y in tiles], pa.int32()),
            "image": pa.array([{"bytes": image, "path": None} for image in images], IMAGE),
        },
        schema=SCHEMA,
    )
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, row_group_size=256)
    os.replace(temporary, path)


def cog_of(project: dict[str, Any]) -> str | None:
    """The COG of a project's imagery, from its OpenAerialMap URL."""
    match = OAM.match(project["imagery_url"])
    return None if match is None else COG.format(match.group(1))


def zoom_of(project_id: int, project: dict[str, Any], cog: str, zoom: int) -> tuple[int, float]:
    """The zoom to fetch for a project (at most `zoom`; 19 when its imagery is no sharper than the tiles) and its metres per pixel."""
    native = native_resolution(cog)
    west, south, east, north = project["bbox"]
    at_19 = metres_per_px(TileMeta(project_id, tile_x((west + east) / 2), tile_y((south + north) / 2), TILE, TILE))[0]
    return min(drone_zoom(native, at_19), zoom), native


def tiles_by_project(ds: Dataset, splits: Sequence[str]) -> dict[int, list[tuple[int, int]]]:
    """The (tile_x, tile_y) of the tiles of `splits`, by project."""
    rows = np.concatenate([ds.split_rows(split) for split in splits])
    keys = ds.keys.take(pa.array(np.sort(rows))).to_pydict()
    tiles: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for project, x, y in zip(keys["project_id"], keys["tile_x"], keys["tile_y"], strict=True):
        tiles[project].append((x, y))
    return dict(tiles)


def build(
    ds: Dataset, out: Path, splits: Sequence[str], zoom: int, workers: int, only: Sequence[int] | None, fetch: Fetch = fetch_url
) -> dict[str, Any]:
    """Write the sharp images of the tiles of `ds` in `splits` to `out`; returns the manifest."""
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    by_project = tiles_by_project(ds, splits)
    manifest: dict[str, Any] = {"zoom": zoom, "splits": list(splits), "projects": {}}
    for number, (project_id, tiles) in enumerate(sorted(by_project.items(), key=lambda item: len(item[1])), 1):
        if only and project_id not in only:
            continue
        info = ds.projects[project_id]
        cog = cog_of(info)
        label = f"[{number}/{len(by_project)}] {project_id} {info['name'][:44]}"
        if cog is None:
            log.info("%s: no OpenAerialMap imagery, skipped", label)
            continue
        project_zoom, native = zoom_of(project_id, info, cog, zoom)
        if project_zoom <= 19:
            log.info("%s: the imagery (%.2f m/px) is no sharper than the tiles, skipped", label, native)
            continue
        path = out / "tiles" / f"train-{project_id:05d}.parquet"
        manifest["projects"][str(project_id)] = {
            "name": info["name"],
            "imagery_url": info["imagery_url"],
            "metres_per_px": native,
            "zoom": project_zoom,
            "tiles": len(tiles),
        }
        if path.exists():
            log.info("%s: done already", label)
            continue
        started = time.time()
        write_project(path, project_id, tiles, cog, fetch, workers)
        log.info("%s: %d tiles at z%d in %.0f s", label, len(tiles), project_zoom, time.time() - started)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="a dataset version: a folder or hub:<repo>@<revision>")
    parser.add_argument("--out", type=Path, default=Path("outputs/context"))
    parser.add_argument(
        "--splits", nargs="+", default=["train"], help="the splits to make images for (the training looks at its own split only)"
    )
    parser.add_argument("--zoom", type=int, default=ZOOM, help="the sharpest zoom to fetch")
    parser.add_argument("--workers", type=int, default=8, help="requests at a time")
    parser.add_argument("--projects", nargs="+", type=int, help="only these projects")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    manifest = build(open_dataset(args.dataset), args.out, args.splits, args.zoom, args.workers, args.projects)
    print(f"{len(manifest['projects'])} projects with sharper imagery, in {args.out}")


if __name__ == "__main__":
    main()
