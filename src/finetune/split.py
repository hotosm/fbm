"""The pool and the eval part of each project of `recipe.SPLIT`, made once per dataset version and kept as a local dataset version per project.

The pool grows from a seed tile, a labelled tile drawn with `recipe.SEED`, taking the nearest tiles first (centre to centre), until it holds
`recipe.POOL_POLYGONS` labels: a patch of the project, as someone labelling a new area would make one. Its order is kept, so a fine-tune with N polygons
takes the shortest start of it that holds N labels, and a smaller N uses a part of the tiles of a larger one. The rest of the project is the eval part,
the same tiles whatever N is.

A label is counted per tile: a building across two tiles is two labels, as the dataset stores it. A building cut by the edge between the pool and the eval
part is not scored on the eval side (`predictions.score` leaves out labels that reach the tile's edge).

`projects/<project>/` is a dataset version in the pipeline.layout format with the pool as `train` and the eval part as `test`, and `pool.json` the pool's order.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from finetune import recipe
from pipeline.layout import Dataset, ProjectEntry, write_version

type TileXY = tuple[int, int]

POOL = "train"  # the split the pool is in, in a project's folder
EVAL = "test"  # and the eval part


@dataclass(frozen=True)
class Project:
    id: int
    folder: Path  # the local dataset version: the pool as POOL, the eval part as EVAL
    pool: list[tuple[TileXY, int]]  # the pool's tiles in the order they are taken, with their labels

    def take(self, polygons: int) -> list[TileXY]:
        """The shortest start of the pool that holds at least `polygons` labels; none for 0."""
        if polygons > self.labels:
            raise SystemExit(f"project {self.id}: its pool holds {self.labels} labels, fewer than {polygons}")
        taken: list[TileXY] = []
        total = 0
        for tile, labels in self.pool:
            if total >= polygons:
                break
            taken.append(tile)
            total += labels
        return taken

    def labels_in(self, tiles: int) -> int:
        """The labels of the first `tiles` tiles of the pool."""
        return sum(labels for _, labels in self.pool[:tiles])

    @property
    def labels(self) -> int:
        return self.labels_in(len(self.pool))


def pool_order(xs: list[int], ys: list[int], labels: list[int], seed: int) -> list[int]:
    """The positions of the tiles of the pool, in the order they are taken: from a labelled tile drawn with `seed`, the nearest first, until they hold
    `recipe.POOL_POLYGONS` labels."""
    labelled = [i for i, n in enumerate(labels) if n > 0]
    start = labelled[int(np.random.default_rng(seed).integers(len(labelled)))]
    x, y = np.array(xs, np.int64), np.array(ys, np.int64)
    distance = (x - xs[start]) ** 2 + (y - ys[start]) ** 2
    order: list[int] = np.lexsort((y, x, distance)).tolist()
    total = np.cumsum(np.array([labels[i] for i in order], np.int64))
    if total[-1] < recipe.POOL_POLYGONS:
        raise ValueError(f"{int(total[-1])} labels, fewer than the pool's {recipe.POOL_POLYGONS}")
    return order[: int(np.searchsorted(total, recipe.POOL_POLYGONS)) + 1]


def _load(folder: Path, project: int) -> Project:
    pool = json.loads((folder / "pool.json").read_text())
    if pool["pool_polygons"] != recipe.POOL_POLYGONS or pool["seed"] != recipe.SEED:
        raise SystemExit(f"{folder} was made with another recipe: delete it to make it again")
    return Project(project, folder, [((int(x), int(y)), int(n)) for x, y, n in pool["tiles"]])


def _make(dataset: Dataset, table: pa.Table, project: int, folder: Path) -> Project:
    """Cut the tiles of one project (`table`, sorted by key) into the pool and the eval part, and write them as a local dataset version in `folder`."""
    xs, ys = table["tile_x"].to_pylist(), table["tile_y"].to_pylist()
    labels = [0 if pieces is None else len(pieces) for pieces in table["labels"].to_pylist()]
    order = pool_order(xs, ys, labels, recipe.SEED * 1_000_003 + project)
    if len(order) == len(xs):
        raise SystemExit(f"project {project}: the pool takes every tile, nothing is left to score")
    in_pool = np.zeros(len(xs), np.bool_)
    in_pool[order] = True
    tables = {POOL: table.filter(pa.array(in_pool)), EVAL: table.filter(pa.array(~in_pool))}
    entry: ProjectEntry = {**dataset.projects[project], "tiles": len(xs)}
    info = dataset.manifest["dataset"]
    write_version(
        tables,
        {project: entry},
        folder,
        version=info["version"],
        label=f"{info['label']}, project {project}: pool and eval part",
        repo=info["repo"],
    )
    tiles = [[xs[i], ys[i], labels[i]] for i in order]
    (folder / "pool.json").write_text(json.dumps({"pool_polygons": recipe.POOL_POLYGONS, "seed": recipe.SEED, "tiles": tiles}) + "\n")
    return _load(folder, project)


def projects(dataset: Dataset, root: Path) -> list[Project]:
    """The projects of `recipe.SPLIT` of `dataset`, cut into the pool and the eval part under `root/projects/`; the ones already there are read back."""
    files = [f for f in dataset.files if f["split"] == recipe.SPLIT]
    if not files:
        raise SystemExit(f"the dataset has no {recipe.SPLIT} split")
    table = pa.concat_tables([pq.read_table(dataset.file(f["path"])) for f in files])
    out: list[Project] = []
    ids: list[int] = table["project_id"].to_pylist()
    for project in sorted(set(ids)):
        folder = root / "projects" / str(project)
        if (folder / "pool.json").exists():
            out.append(_load(folder, project))
        else:
            print(f"cutting project {project} into the pool and the eval part")
            out.append(_make(dataset, table.filter(pa.array([i == project for i in ids])), project, folder))
    return out
