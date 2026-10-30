"""Keep the building channel of the tiles that were reviewed in a local file, so that detectors that use it can be tried quickly.

    uv run python scripts/cache_masks.py --out build/audit/masks

Reading a prediction set's channels from the hub costs about 40 MB per 1,000 tiles and is slow; this reads only the row groups that hold a
tile of `votes.json`, a few at a time, and writes `<out>/<model>.npz` (the `mask` levels of each tile, uint8, keyed `project-x-y`).
"""

# pyright: basic
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import (
    MODELS,
    PREDICTIONS_REPO,
    PREDICTIONS_REVISION,
    sharp_projects,
)
from predictions.format import LEVELS, SIZE, unpack

VOTES = Path(__file__).with_name("votes.json")


class CachedMasks:
    """The building channel of the reviewed tiles of one model, from `cache_masks.py`."""

    def __init__(self, path: Path) -> None:
        self._levels = dict(np.load(path))

    def __contains__(self, key: tuple[int, int, int]) -> bool:
        return "-".join(map(str, key)) in self._levels

    def mask(self, key: tuple[int, int, int]) -> np.ndarray:
        return self._levels["-".join(map(str, key))].astype(np.float32) / (LEVELS - 1)


def read_model(name: str, wanted: set[tuple[int, int, int]], threads: int) -> dict[str, np.ndarray]:
    fs = HfFileSystem()
    path = f"datasets/{PREDICTIONS_REPO}@{PREDICTIONS_REVISION}/predictions/{name}/channels.parquet"
    ids = pq.ParquetFile(fs.open(path, "rb", block_size=1 << 20)).read(columns=["project_id", "tile_id"])  # pyright: ignore[reportArgumentType]  # an fsspec file is a file object for pyarrow
    metadata = pq.ParquetFile(fs.open(path, "rb")).metadata  # pyright: ignore[reportArgumentType]  # as above
    where: dict[int, list[tuple[int, tuple[int, int, int]]]] = {}
    row = 0
    for group in range(metadata.num_row_groups):
        for offset in range(metadata.row_group(group).num_rows):
            _, x, y, _ = ids["tile_id"][row].as_py().split("-")
            key = (ids["project_id"][row].as_py(), int(x), int(y))
            if key in wanted:
                where.setdefault(group, []).append((offset, key))
            row += 1
    print(f"{name}: {sum(map(len, where.values()))} tiles in {len(where)} row groups", flush=True)

    def one(group: int) -> dict[str, np.ndarray]:
        cells = pq.ParquetFile(fs.open(path, "rb", block_size=1 << 20)).read_row_group(group, columns=["mask"])["mask"]  # pyright: ignore[reportArgumentType]  # as above
        return {"-".join(map(str, key)): unpack(cells[offset].as_py()).reshape(SIZE, SIZE) for offset, key in where[group]}

    out: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(threads) as pool:
        for done, part in enumerate(pool.map(one, sorted(where)), 1):
            out.update(part)
            print(f"{name}: {done}/{len(where)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("build/audit/masks"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--scan", type=int, default=0, help="also this many random tiles of every project with sharp imagery, for `evaluate.py` (seed 0)")
    args = parser.parse_args()
    wanted = {(v["project"], *v["tile"]) for v in json.loads(VOTES.read_text())["votes"] if v["sharp"]}
    if args.scan:
        ds = open_dataset(args.dataset)
        sharp = sharp_projects()
        keys = list(zip(*(ds.keys.column(c).to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True))
        rng = np.random.default_rng(0)
        for project in sorted(sharp & set(ds.projects)):
            mine = [k for k in keys if k[0] == project]
            wanted |= {mine[i] for i in rng.choice(len(mine), size=min(len(mine), args.scan), replace=False)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        target = args.out / f"{name}.npz"
        have = dict(np.load(target)) if target.exists() else {}
        missing = {k for k in wanted if "-".join(map(str, k)) not in have}
        if missing:
            np.savez_compressed(target, **have, **read_model(name, missing, args.threads))  # pyright: ignore[reportArgumentType]  # the stub reads a key as a keyword of its own


if __name__ == "__main__":
    main()
