"""Which building lies under each patch of the index.

    uv run python -m vector_search.labels INDEX_DIR

Every label of the index's dataset version is drawn into its tile (256 x 256, each building as its own value) and every 8 x 8 px patch is
given the building that covers most of it. Written next to the vectors, one row per patch like `patches.f16`:

    label_id.i64     OSM id of that building, 0 where no label touches the patch
    label_cover.u8   share of the patch it covers, 0..255
    label_any.u8     share of the patch covered by any label at all (labels may touch, so this can be the larger)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from numpy.typing import NDArray
from shapely import wkb

from pipeline.layout import DATASET_REPO, Dataset, Piece
from predictions.geo import pixels
from vector_search.constants import GRID, PATCH_PX
from vector_search.index import PER, key_of

SIZE = GRID * PATCH_PX
SUB = 4  # fillPoly sub-pixel bits


def draw(pieces: list[Piece], x: int, y: int) -> tuple[NDArray[np.uint16], list[int]]:
    """The labels of a tile as a (SIZE, SIZE) uint16 image of 1-based piece numbers, and the OSM id of each piece."""
    image = np.zeros((SIZE, SIZE), np.uint16)
    ids: list[int] = []
    for piece in pieces:
        parts = [p for p in shapely.get_parts(wkb.loads(piece["geometry"])) if p.geom_type == "Polygon" and not p.is_empty]
        if not parts:
            continue
        ids.append(int(piece["osm_id"]))
        for p in parts:
            pts = np.round(pixels(np.asarray(p.exterior.coords, np.float64), x, y, SIZE) * (1 << SUB)).astype(np.int32)
            cv2.fillPoly(image, [pts], len(ids), shift=SUB)
    return image, ids


def patch_labels(image: NDArray[np.uint16], ids: list[int]) -> tuple[NDArray[np.int64], NDArray[np.uint8], NDArray[np.uint8]]:
    """Per patch (GRID * GRID, row-major): the OSM id covering most of it, that cover (0..255) and the cover by any label (0..255)."""
    area = PATCH_PX * PATCH_PX
    blocks = image.reshape(GRID, PATCH_PX, GRID, PATCH_PX)
    any_cover = (blocks > 0).sum(axis=(1, 3))
    best = np.zeros((GRID, GRID), np.int64)
    best_n = np.zeros((GRID, GRID), np.int32)
    for k, osm_id in enumerate(ids, start=1):
        n = (blocks == k).sum(axis=(1, 3))
        better = n > best_n
        best[better], best_n[better] = osm_id, n[better]

    def to_byte(n: NDArray[np.integer]) -> NDArray[np.uint8]:
        return np.rint(n * 255 / area).astype(np.uint8).reshape(-1)

    return best.reshape(-1), to_byte(best_n), to_byte(any_cover)


def main() -> None:
    directory = Path(sys.argv[1])
    meta = json.loads((directory / "meta.json").read_text())
    repo, _, revision = meta["dataset"].partition("@")
    ds = Dataset(repo=repo or DATASET_REPO, revision=revision or None)
    tiles = np.load(directory / "tiles.npy")
    keys = key_of(tiles[:, 0], tiles[:, 1], tiles[:, 2])
    T = len(tiles)
    ids = np.memmap(directory / "label_id.i64", np.int64, "w+", shape=(T, PER))
    cover = np.memmap(directory / "label_cover.u8", np.uint8, "w+", shape=(T, PER))
    anyc = np.memmap(directory / "label_any.u8", np.uint8, "w+", shape=(T, PER))
    seen = 0
    for f in ds.files:
        table = pq.read_table(
            ds.file(f["path"]), columns=["project_id", "tile_x", "tile_y", "labels"], filters=[("project_id", "in", meta["projects"])]
        )
        for p, x, y, labels in zip(
            table["project_id"].to_pylist(),
            table["tile_x"].to_pylist(),
            table["tile_y"].to_pylist(),
            table["labels"].to_pylist(),
            strict=True,
        ):
            i = int(np.searchsorted(keys, key_of(p, x, y)))
            if i >= T or keys[i] != key_of(p, x, y):
                continue
            image, osm = draw(labels, x, y)
            ids[i], cover[i], anyc[i] = patch_labels(image, osm)
            seen += 1
        print(f"{seen}/{T} tiles", flush=True)
    for m in (ids, cover, anyc):
        m.flush()
    print(f"{int((anyc >= 128).sum())} of {T * PER} patches are at least half under a label")


if __name__ == "__main__":
    main()
