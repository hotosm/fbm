"""Embed every patch of the tiles of a dataset version into a flat on-disk index.

    uv run python -m vector_search.embed OUT_DIR [--revision v0.3] [--skip 18571,...]

OUT_DIR gets `meta.json`, `tiles.npy` ((T, 3) int32: project, tile_x, tile_y, sorted), `patches.f16` (T x 1024 x 384, the tiles in that order) and
`means.f16`. A run that is stopped goes on where it was: `done.npy` says which tiles are written.
"""

import argparse
import io
import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray
from PIL import Image

from pipeline.layout import DATASET_REPO, Dataset
from vector_search.constants import DIM, GRID, MODEL, PATCH_PX
from vector_search.encoder import Encoder

SKIP = {18571, 18604, 18618, 29081, 29112, 29145, 16722, 16698}  # Myanmar and Peru: large, satellite or unreliable imagery
BATCH = 32


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--revision", default="v0.3")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    ds = Dataset(repo=DATASET_REPO, revision=a.revision)
    skip = SKIP | {int(p) for p in a.skip.split(",") if p}
    projects = sorted(p for p in ds.projects if p not in skip)
    keys = np.column_stack([ds.keys[c].to_numpy() for c in ("project_id", "tile_x", "tile_y")]).astype(np.int32)
    tiles = keys[np.isin(keys[:, 0], projects)]
    tiles = tiles[np.lexsort((tiles[:, 2], tiles[:, 1], tiles[:, 0]))]
    T = len(tiles)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "tiles.npy", tiles)
    (a.out / "meta.json").write_text(
        json.dumps(
            {
                "version": 1,
                "dataset": f"{DATASET_REPO}@{a.revision}",
                "model": MODEL,
                "grid": GRID,
                "patch_px": PATCH_PX,
                "dim": DIM,
                "tiles": T,
                "patches": T * GRID * GRID,
                "projects": projects,
                "excluded_projects": sorted(skip),
            },
            indent=1,
        )
    )
    mode: Literal["r+", "w+"] = "r+" if (a.out / "patches.f16").exists() else "w+"
    patches = np.memmap(a.out / "patches.f16", np.float16, mode, shape=(T, GRID * GRID, DIM))
    means = np.memmap(a.out / "means.f16", np.float16, mode, shape=(T, DIM))
    done_path = a.out / "done.npy"
    done = np.load(done_path) if done_path.exists() else np.zeros(T, bool)
    print(f"{T} tiles of {len(projects)} projects, {int(done.sum())} done", flush=True)

    # tile key -> its position in the sorted list
    order = {tuple(k): i for i, k in enumerate(tiles.tolist())}
    enc = Encoder()
    started, count = time.time(), 0
    pending: list[tuple[int, NDArray[np.uint8]]] = []

    def flush() -> None:
        nonlocal count
        if not pending:
            return
        v, m = enc([img for _, img in pending])
        for (i, _), vi, mi in zip(pending, v, m, strict=True):
            patches[i], means[i] = vi, mi
            done[i] = True
        count += len(pending)
        pending.clear()
        if count % (BATCH * 20) == 0:
            patches.flush()
            means.flush()
            np.save(done_path, done)
            rate = count / (time.time() - started)
            print(
                f"{int(done.sum())}/{T} tiles, {rate:.1f} tiles/s, about {(T - int(done.sum())) / max(rate, 1e-6) / 60:.0f} min left",
                flush=True,
            )

    for f in ds.files:
        table = pq.read_table(
            ds.file(f["path"]), columns=["project_id", "tile_x", "tile_y", "image"], filters=[("project_id", "in", projects)]
        )
        for p, x, y, img in zip(
            table["project_id"].to_pylist(),
            table["tile_x"].to_pylist(),
            table["tile_y"].to_pylist(),
            table["image"].to_pylist(),
            strict=True,
        ):
            i = order[(p, x, y)]
            if done[i]:
                continue
            with Image.open(io.BytesIO(img["bytes"])) as im:
                pending.append((i, np.asarray(im.convert("RGB"))))
            if len(pending) == BATCH:
                flush()
    flush()
    patches.flush()
    means.flush()
    np.save(done_path, done)
    print("done", int(done.sum()), "of", T, flush=True)


if __name__ == "__main__":
    main()
