"""Tiles of the training split that look like a project: its buildings, as the published model finds them, and its colours.

The project is described by every one of its tiles, the pool and the eval part, without their labels: the buildings are those the published model predicts
(the strided predictions of the run with N = 0), and the colours are those of `recipe.REFERENCES` tiles spread over the project. Nothing of the eval part's
labels is read.

A tile is described by the pieces of buildings it holds (`features`): how many, how much of the tile they cover, how large they are and how rectangular. The
training split is described by its labels in the same way. `matched_rows` draws project tiles at random and takes for each the training tile nearest to it,
each training tile once, so the chosen tiles follow the project's mix of empty, sparse, dense, small and large.

A window of a chosen tile is recoloured to one of the reference tiles (`Recoloured`): the mean and the spread of each channel in Lab, as Reinhard et al. transfer colour.
"""

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from finetune import recipe
from pipeline.layout import Dataset as LayoutDataset
from pipeline.steps.nodata import padding
from training.hot_worker.data import STORE, Tiles, WindowedTiles
from training.hot_worker.preprocess import Label, TileXY, pixel_polygons, tile_lat
from training.hot_worker.windows import Ranges

FEATURES = ("log_count", "coverage", "log_area", "rectangularity")
EARTH = 40_075_016.686  # m, the equator
CHUNK = 2000  # training tiles read at once

type Features = NDArray[np.float64]  # (tiles, len(FEATURES))
type Lab = NDArray[np.float64]  # (references, 2, 3): the mean and the standard deviation of L, a and b


def _metres_per_px(tile_y: int) -> float:
    """The side of a pixel of a STORE px tile at row `tile_y`, at the tile's middle latitude."""
    return EARTH * math.cos(math.radians(tile_lat(tile_y + 0.5))) / (2**19 * STORE)


def features(geometries: Sequence[bytes], tile: TileXY) -> NDArray[np.float64]:
    """The FEATURES of a tile from the WKB pieces of buildings it holds (lon/lat). An empty tile has 0 for all of them."""
    polygons = pixel_polygons([Label(geometry=g) for g in geometries], tile, STORE)
    if not polygons:
        return np.zeros(len(FEATURES))
    scale = _metres_per_px(tile[1]) ** 2
    areas = np.array([p.area for p in polygons]) * scale
    rectangles = np.array([shapely.minimum_rotated_rectangle(p).area for p in polygons]) * scale
    tile_area = STORE * STORE * scale
    return np.array(
        [
            math.log1p(len(polygons)),
            min(1.0, float(areas.sum()) / tile_area),
            float(np.median(np.log(np.maximum(areas, 1.0)))),
            float(np.mean(areas / np.maximum(rectangles, 1e-9))),
        ]
    )


def _wkb(pieces: object) -> list[bytes]:
    """The geometries of a `labels` or `instances` cell (a list of dicts with `geometry`, or None)."""
    if not isinstance(pieces, list):
        return []
    return [g for piece in pieces if isinstance(piece, dict) and isinstance(g := piece.get("geometry"), bytes)]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # a cell of a pyarrow list column


def project_features(polygons: Path) -> tuple[list[TileXY], Features]:
    """The tiles of a project's strided predictions (`polygons.parquet`) and their FEATURES."""
    table = pq.read_table(polygons, columns=["tile_x", "tile_y", "instances"])
    tiles: list[TileXY] = list(zip(table["tile_x"].to_pylist(), table["tile_y"].to_pylist(), strict=True))
    cells: list[object] = table["instances"].to_pylist()
    return tiles, np.stack([features(_wkb(cell), tile) for cell, tile in zip(cells, tiles, strict=True)])


def train_features(tiles: Tiles, cache: Path) -> Features:
    """The FEATURES of every tile of the training split from its labels, in row order; kept in `cache`."""
    if cache.exists():
        stored = np.load(cache)
        if len(stored) == len(tiles):
            return stored
    rows: list[NDArray[np.float64]] = []
    for first in range(0, len(tiles), CHUNK):
        print(f"  features of training tiles {first}-{min(first + CHUNK, len(tiles))} of {len(tiles)}")
        rows += [features(_wkb(labels), tile) for labels, tile in tiles.labels_of(first, CHUNK)]
    out = np.stack(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def matched_rows(project: Features, train: Features, count: int, seed: int) -> NDArray[np.intp]:
    """`count` rows of `train`: for project tiles drawn at random, the nearest training tile not taken yet, in features scaled by the project's spread."""
    spread = np.maximum(np.concatenate([project, train]).std(0), 1e-6)
    p, t = project / spread, train / spread
    rng = np.random.default_rng(seed)
    taken = np.zeros(len(train), np.bool_)
    out: list[int] = []
    for i in rng.integers(len(project), size=count):
        distance = ((t - p[i]) ** 2).sum(1)
        distance[taken] = np.inf
        row = int(np.argmin(distance))
        taken[row] = True
        out.append(row)
    return np.array(sorted(out), np.intp)


def _lab_stats(image: NDArray[np.uint8], seen: NDArray[np.bool_]) -> NDArray[np.float64]:
    """The mean and the standard deviation of L, a and b over the `seen` pixels of an RGB image, (2, 3)."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float64)[seen]
    return np.stack([lab.mean(0), np.maximum(lab.std(0), 1.0)])


def tile_colours(image: NDArray[np.uint8]) -> NDArray[np.float64]:
    """The Lab mean and spread of a tile without its black or white no-data padding, (2, 3)."""
    return _lab_stats(image, ~padding(image))


def spread_tiles(tiles: Sequence[TileXY], count: int) -> list[int]:
    """`count` of `tiles` spread over the map: the one nearest the middle, then each time the one farthest from those taken."""
    xy = np.array(tiles, np.float64)
    chosen = [int(np.argmin(((xy - xy.mean(0)) ** 2).sum(1)))]
    nearest = ((xy - xy[chosen[0]]) ** 2).sum(1)
    while len(chosen) < min(count, len(tiles)):
        chosen.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, ((xy - xy[chosen[-1]]) ** 2).sum(1))
    return chosen


def references(project: LayoutDataset) -> Lab:
    """The colours of `recipe.REFERENCES` tiles spread over every tile of the project, (references, 2, 3), without their black or white no-data padding."""
    keys = project.keys
    tiles: list[TileXY] = list(zip(keys["tile_x"].to_pylist(), keys["tile_y"].to_pylist(), strict=True))
    rows = sorted(spread_tiles(tiles, recipe.REFERENCES))
    stats = [tile_colours(tile.image) for tile in project.tiles(rows)]
    return np.stack(stats)


def recolour(image: NDArray[np.uint8], seen: NDArray[np.bool_], reference: NDArray[np.float64]) -> NDArray[np.uint8]:
    """`image` (S, S, 3) RGB with the Lab mean and spread of its `seen` pixels moved to those of `reference` (2, 3); the rest is left."""
    if not seen.any():
        return image
    source = _lab_stats(image, seen)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float64)
    moved = (lab - source[0]) / source[1] * reference[1] + reference[0]
    clipped: NDArray[np.uint8] = np.clip(moved, 0, 255).astype(np.uint8)
    rgb = np.asarray(cv2.cvtColor(clipped, cv2.COLOR_LAB2RGB), np.uint8)
    out = image.copy()
    out[seen] = rgb[seen]
    return out


class Recoloured(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """The samples of `windows`, each recoloured to a reference drawn at random (as they are without `recipe.RECOLOUR_MATCHED`); the padding of a training tile
    is left as it is."""

    def __init__(self, windows: WindowedTiles, colours: Lab) -> None:
        self.windows, self.colours = windows, colours

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        rng = self.windows.rng()
        sample = self.windows.sample(i, rng)
        reference = self.colours[int(rng.integers(len(self.colours)))]
        image = (
            recolour(sample.image, (sample.valid[0] > 0) & ~padding(sample.image), reference) if recipe.RECOLOUR_MATCHED else sample.image
        )
        return (
            torch.from_numpy(image),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.targets),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.valid),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.weights),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
        )


def matched_samples(train: Tiles, rows: NDArray[np.intp], colours: Lab, size: int) -> Recoloured:
    """Windows of `rows` of the training split at `size` px, as training draws them, each recoloured to one of `colours`. A window sees only the chosen tiles."""
    cfg = replace(train.cfg, img_size=size)
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    return Recoloured(WindowedTiles(train.ds, rows, cfg, ranges, {}, None), colours)
