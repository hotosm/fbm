"""The tiles of a split: images and target maps, made in loader processes.

The tiles that are validated on are read tile by tile (`Tiles`). The training split is read through windows (`WindowedTiles`): each sample
is a view of the map around a tile that is shifted, zoomed and rotated at random, made from that tile and its neighbours.
With `--ignore` (the default), the areas of the dataset's `ignore.parquet` (where the labels likely miss a building, see the pipeline step
`missing`) count for IGNORE_WEIGHT of a pixel in the loss; the pixels that see no tile count for nothing.
"""

import faulthandler
import os
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import shapely
import torch
import torch.nn.functional as F
from datasets import Dataset as HFDataset
from datasets import Image, concatenate_datasets, load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from shapely import wkb
from shapely.geometry.base import BaseGeometry
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .targets import (
    EPS_PX,
    Label,
    TileXY,
    edge_of_image,
    filled_polygons,
    rasterise,
    rasterise_polygons,
)
from .weights import NEUTRAL, Weights, load_project_weights
from .windows import (
    Ranges,
    Window,
    draw_window,
    join_pieces,
    label_geometries,
    render_image,
    seen_pixels,
    seen_region,
    to_pixels,
)

STORE = 256  # tiles are kept at this size, the native one; a validation batch is scaled up on the GPU, a training image is rendered at the size of the model's input
SHARP = 512  # the size of the tiles of the context: the same z19 tile from imagery twice as sharp
COLUMNS = ("tile_x", "tile_y", "image", "labels")
IGNORE_FILE = "ignore.parquet"  # next to the manifest: project_id, tile_x, tile_y, ignore (WKB polygons, lon/lat)
IGNORE_WEIGHT = 0.5  # the loss share of a pixel in an ignore area: the labels there are doubtful, not known to be wrong

type Key = tuple[int, int, int]  # project_id, tile_x, tile_y


def decode_image(data: bytes, size: int = STORE) -> np.ndarray:
    """A JPEG or PNG -> (size, size, 3) uint8 RGB."""
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("a tile image could not be decoded")
    image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    return image


def _load(cfg: Config, source: str, split: str, revision: str | None) -> HFDataset:
    ds = load_dataset(source, split=split, revision=revision, cache_dir=str(cfg.work / "hf"))
    return ds.cast_column("image", Image(decode=False))


def _keys(ds: HFDataset, rows: Iterable[int]) -> list[Key]:
    """(project_id, tile_x, tile_y) of the rows."""
    columns = ds.select_columns(["project_id", "tile_x", "tile_y"])[[int(i) for i in rows]]
    return list(zip(columns["project_id"], columns["tile_x"], columns["tile_y"], strict=True))


def load_ignore(cfg: Config) -> dict[Key, list[bytes]] | None:
    """The ignore areas of the dataset's tiles, by key: WKB polygons in lon/lat. None for a dataset without the file (versions
    before v0.4)."""
    local = Path(cfg.dataset)
    if local.is_dir():
        path = local / IGNORE_FILE
        if not path.exists():
            return None
    else:
        try:
            path = Path(hf_hub_download(cfg.dataset, IGNORE_FILE, repo_type="dataset", revision=cfg.revision, cache_dir=str(cfg.work / "hf")))
        except EntryNotFoundError:
            return None
    table = HFDataset.from_parquet(str(path), cache_dir=str(cfg.work / "hf"))
    columns = (table[c] for c in ("project_id", "tile_x", "tile_y", "ignore"))
    return {(p, x, y): areas for p, x, y, areas in zip(*columns, strict=True) if areas}


def paint(polygons: Iterable[BaseGeometry], size: int) -> np.ndarray:
    """(size, size) bool: the pixels inside one of `polygons` (in pixels of the image, centres at i + .5), with their holes
    filled; cv2 counts the pixels on the outline too, so an area comes out up to a pixel larger, which is the safe side."""
    out = np.zeros((size, size), np.uint8)
    rings = [
        np.round((np.asarray(part.exterior.coords) - 0.5) * 16).astype(np.int32)  # cv2's pixel centres are at integers; 4 bits of sub-pixel
        for polygon in polygons
        for part in shapely.get_parts(polygon)
        if part.geom_type == "Polygon" and not part.is_empty
    ]
    if rings:
        cv2.fillPoly(out, rings, 1, shift=4)
    return out.astype(bool)


class Tiles(Dataset[tuple[Tensor, Tensor]]):
    """One split, tile by tile. A sample is the image (STORE, STORE, 3) uint8 and its target maps (4, S, S) uint8, both made on the fly."""

    def __init__(self, ds: HFDataset, indices: np.ndarray, cfg: Config) -> None:
        self.ds, self.indices, self.cfg = ds, indices, cfg
        self._labels = ds.select_columns(["tile_x", "tile_y", "labels"])  # no images: for the panoptic quality

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        row = self.ds[int(self.indices[i])]
        image = decode_image(row["image"]["bytes"])
        targets = rasterise(
            row["labels"], (row["tile_x"], row["tile_y"]), self.cfg.img_size, self.cfg.border_radius, self.cfg.interior_margin
        )
        return torch.from_numpy(image), torch.from_numpy(targets)

    def labels_of(self, first: int, count: int) -> list[tuple[Sequence[Label], TileXY]]:
        """The labels and the tile coordinates of tiles first .. first + count - 1 of this split."""
        rows = self._labels[[int(i) for i in self.indices[first : first + count]]]
        return [(labels, (x, y)) for labels, x, y in zip(rows["labels"], rows["tile_x"], rows["tile_y"], strict=True)]


class Context:
    """The tiles of a dataset again, from imagery twice as sharp (`build-context`): a SHARP x SHARP image for a key."""

    def __init__(self, ds: HFDataset) -> None:
        self.ds = ds
        self.rows = {key: row for row, key in enumerate(_keys(ds, range(len(ds))))}

    def image(self, key: Key) -> np.ndarray | None:
        """The sharp image of a tile, or None when the project's imagery is no sharper than the tile."""
        row = self.rows.get(key)
        return None if row is None else decode_image(self.ds[row]["image"]["bytes"], SHARP)


class Sample(NamedTuple):
    image: np.ndarray  # (S, S, 3) uint8
    targets: np.ndarray  # (4, S, S) uint8
    valid: np.ndarray  # (S, S) float32, each pixel's share of the loss: 1 where the window sees a tile, IGNORE_WEIGHT in an ignore area, 0 elsewhere
    weights: np.ndarray  # (3,) float32, the project's loss weights
    sharp: bool  # whether the image is from the context


class WindowedTiles(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """One split as windows. A sample is a view of the map around a tile, drawn at random: shifted, zoomed in or out and
    rotated (`windows.Ranges`), made from the tile and its neighbours of the same project and split. Its image and targets are
    (S, S, 3) and (4, S, S) uint8, `valid` (S, S) tells where the window sees a tile, and `weights` (3,) is the project's."""

    def __init__(
        self,
        ds: HFDataset,
        indices: np.ndarray,
        cfg: Config,
        ranges: Ranges,
        weights: dict[int, Weights],
        context: Context | None,
        ignore: Mapping[Key, Sequence[bytes]] | None = None,
    ) -> None:
        self.ds = ds
        self.indices = indices
        self.cfg = cfg
        self.ranges = ranges
        self.weights = weights
        self.context = context
        self.ignore = ignore  # the ignore areas by tile key (`load_ignore`), or None
        self.keys = _keys(ds, indices)
        self.row_of = {key: int(row) for key, row in zip(self.keys, indices, strict=True)}  # the tiles a window may look at: this split's
        self._rng: np.random.Generator | None = None
        self._rng_pid = -1

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sample = self.sample(i, self.rng())
        return (
            torch.from_numpy(sample.image),
            torch.from_numpy(sample.targets),
            torch.from_numpy(sample.valid),
            torch.from_numpy(sample.weights),
        )

    def rng(self) -> np.random.Generator:
        """A generator of this process. A loader worker is forked, so each one makes its own, from the seed torch gave it."""
        if self._rng is None or self._rng_pid != os.getpid():
            self._rng, self._rng_pid = np.random.default_rng(torch.initial_seed()), os.getpid()
        return self._rng

    def sample(self, i: int, rng: np.random.Generator) -> Sample:
        """Sample i: a window drawn around the tile, from the sharp images or not, rendered."""
        project, window, sharp = self.draw(i, rng)
        return self.render(project, window, sharp)

    def draw(self, i: int, rng: np.random.Generator) -> tuple[int, Window, bool]:
        """The project of sample i, the window drawn around its tile, and whether to use the sharp images."""
        project, x, y = self.keys[i]
        reach = self.ranges.reach
        nearby = {
            (tx, ty) for ty in range(y - reach, y + reach + 1) for tx in range(x - reach, x + reach + 1) if (project, tx, ty) in self.row_of
        }
        window = draw_window(rng, self.ranges, (x, y), nearby, self.cfg.img_size)
        return project, window, self.context is not None and rng.random() < self.cfg.sharp_share

    def render(self, project: int, window: Window, sharp: bool) -> Sample:
        """What `window` sees of the project: the tiles of this split under it, as an image and as targets."""
        size = self.cfg.img_size
        seen = {tile for tile in window.tiles() if (project, *tile) in self.row_of}
        rows = {tile: self.ds[self.row_of[(project, *tile)]] for tile in seen}
        images, per_tile = self._images(project, rows, sharp)
        image = render_image(window, images, size, per_tile)
        targets = self._targets(window, rows)
        weights = np.array(self.weights.get(project, NEUTRAL), np.float32)
        valid = seen_pixels(window, seen, size).astype(np.float32)
        if self.ignore:
            areas = [to_pixels(wkb.loads(area), window, size) for tile in seen for area in self.ignore.get((project, *tile), ())]
            if areas:
                valid[paint(areas, size).astype(bool)] *= IGNORE_WEIGHT
        return Sample(image, targets, valid, weights, per_tile == SHARP)

    def _targets(self, window: Window, rows: dict[TileXY, dict[str, Any]]) -> np.ndarray:
        """The target maps of the window, from the labels of the tiles in `rows`, which are the tiles it sees."""
        size = self.cfg.img_size
        buildings = join_pieces(chain.from_iterable(label_geometries(row["labels"], tile) for tile, row in rows.items()))
        polygons = [polygon for building in buildings for polygon in filled_polygons(to_pixels(building, window, size))]
        # an outline on the edge of the image or on the edge of what the window sees is where the labels end, not the building
        cut = shapely.union_all([edge_of_image(size), seen_region(window, rows.keys(), size).boundary.buffer(EPS_PX)])
        return rasterise_polygons(polygons, size, self.cfg.border_radius, self.cfg.interior_margin, cut)

    def _images(self, project: int, rows: dict[TileXY, dict[str, Any]], sharp: bool) -> tuple[dict[TileXY, np.ndarray], int]:
        """The images of the tiles in `rows` and their size. With `sharp`, the sharp images of the context, and for a tile that
        the context does not have the stored image scaled up; but when it has none of them, the stored images as they are."""
        if sharp and self.context is not None:
            sharper = {tile: self.context.image((project, *tile)) for tile in rows}
            if any(image is not None for image in sharper.values()):
                return {tile: image if image is not None else self._enlarged(rows[tile]) for tile, image in sharper.items()}, SHARP
        return {tile: decode_image(row["image"]["bytes"]) for tile, row in rows.items()}, STORE

    @staticmethod
    def _enlarged(row: dict[str, Any]) -> np.ndarray:
        return cv2.resize(decode_image(row["image"]["bytes"]), (SHARP, SHARP), interpolation=cv2.INTER_LINEAR)


def _indices(ds: HFDataset, cfg: Config) -> np.ndarray:
    missing = [c for c in COLUMNS if c not in ds.column_names]
    if missing:
        raise ValueError(f"columns {missing} not in the dataset (it has {ds.column_names}): not the pipeline.layout format")
    return np.arange(min(len(ds), cfg.limit) if cfg.limit else len(ds))


def load_split(cfg: Config, split: str) -> Tiles:
    ds = _load(cfg, cfg.dataset, split, cfg.revision)
    return Tiles(ds, _indices(ds, cfg), cfg)


def training_sample(train: WindowedTiles, count: int, seed: int) -> Tiles:
    """A fixed sample of `count` training tiles, as they are stored (not windowed). A tile is drawn with a chance in proportion to the
    weight of its project, so the sample counts the projects as the loss does, and it spreads over all of them instead of taking the
    first tiles of a split, which are those of one project."""
    weights = np.array([train.weights.get(project, NEUTRAL)[0] for project, _, _ in train.keys], np.float64)
    picked = np.random.default_rng(seed).choice(len(weights), size=min(count, len(weights)), replace=False, p=weights / weights.sum())
    return Tiles(train.ds, train.indices[np.sort(picked)], train.cfg)


def load_windowed(cfg: Config, split: str) -> WindowedTiles:
    """The split for training (`split` may join several with +, as `train+validation`): windows of cfg.shift, cfg.min_side, cfg.max_side and cfg.max_angle, with the loss weights of
    cfg.project_weights and the sharp images of cfg.context, when they are given."""
    ds = _load(cfg, cfg.dataset, split, cfg.revision)
    weights = load_project_weights(cfg.project_weights) if cfg.project_weights else {}
    context = (
        Context(concatenate_datasets([_load(cfg, source, "train", None) for source in cfg.context.split(",")])) if cfg.context else None
    )
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    return WindowedTiles(ds, _indices(ds, cfg), cfg, ranges, weights, context, load_ignore(cfg) if cfg.ignore else None)


def _init_worker(_: int) -> None:
    faulthandler.enable()  # a segfault in a worker leaves a stack in the log
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def make_loader(tiles: Dataset[Any], cfg: Config, shuffle: bool, seed: int | None = None) -> DataLoader[Any]:
    """Batches of cfg.batch_size. The training loader drops the ragged tail, so the compiled graph keeps one shape."""
    generator = torch.Generator().manual_seed(cfg.seed if seed is None else seed)  # the shuffling order and the workers' seeds
    return DataLoader(
        tiles,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        generator=generator,
        drop_last=shuffle,
        num_workers=cfg.procs,
        worker_init_fn=_init_worker,
        multiprocessing_context="fork",
        pin_memory=cfg.torch_device.type == "cuda",
        persistent_workers=shuffle,
        prefetch_factor=4,
    )


def upsample(images: Tensor, size: int) -> Tensor:
    """(B, H, W, 3) uint8 on the device -> (B, 3, size, size) float in [0, 1], bilinear like cv2.INTER_LINEAR."""
    x = images.permute(0, 3, 1, 2).float() / 255
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
