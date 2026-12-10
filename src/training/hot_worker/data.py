"""The tiles of a split: images and target maps, made in loader processes.

The validation and test splits are read tile by tile (`Tiles`). The training split is read through windows (`WindowedTiles`): each sample
is a view of the map around a tile that is shifted, zoomed and rotated at random, made from that tile and its neighbours.
The pixels of a training sample that see no tile count for nothing in the losses.
"""

import faulthandler
import os
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import NamedTuple, TypedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset as HFDataset
from datasets import (
    Image,
    concatenate_datasets,
    load_dataset,  # pyright: ignore[reportUnknownVariableType]  # datasets' overloads are partly untyped
)
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from . import recipe
from .config import Config
from .preprocess import (
    Label,
    TileXY,
    decode_image,
    render_image,
    tile_targets,
    valid_mask,
    window_targets,
)
from .weights import NEUTRAL, Weights, load_project_weights
from .windows import (
    Ranges,
    Window,
    draw_window,
    tile_window,
)

STORE = 256  # tiles are kept at this size, the native one; a validation batch is scaled up on the GPU, a training image is rendered at the size of the model's input
SHARP = 512  # the size of the tiles of the context: the same z19 tile from imagery twice as sharp
COLUMNS = ("tile_x", "tile_y", "image", "labels")

type Key = tuple[int, int, int]  # project_id, tile_x, tile_y


class ImageBytes(TypedDict):
    bytes: bytes


class Row(TypedDict):
    """The columns of a row of the dataset that are read."""

    tile_x: int
    tile_y: int
    image: ImageBytes
    labels: Sequence[Label] | None


class KeyColumns(TypedDict):
    project_id: list[int]
    tile_x: list[int]
    tile_y: list[int]


class LabelColumns(TypedDict):
    tile_x: list[int]
    tile_y: list[int]
    labels: list[Sequence[Label]]


def _row(ds: HFDataset, i: int) -> Row:
    return ds[i]  # pyright: ignore[reportReturnType, reportUnknownVariableType]  # datasets returns a bare dict of the columns


def _key_columns(ds: HFDataset, rows: Iterable[int]) -> KeyColumns:
    return ds.select_columns(["project_id", "tile_x", "tile_y"])[[int(i) for i in rows]]  # pyright: ignore[reportReturnType, reportUnknownVariableType]  # a bare dict


def _label_columns(ds: HFDataset, rows: Iterable[int]) -> LabelColumns:
    return ds[[int(i) for i in rows]]  # pyright: ignore[reportReturnType, reportUnknownVariableType]  # a bare dict


def _load(cfg: Config, source: str, split: str, revision: str | None) -> HFDataset:
    # the files of the split by their names, as pipeline.layout names them: the dataset card's `configs` may lack a split whose files are there (the v1.1 card has no test split)
    ds: HFDataset = load_dataset(
        source, data_files={split: f"tiles/{split}-*.parquet"}, split=split, revision=revision, cache_dir=str(cfg.work / "hf")
    )
    return ds.cast_column("image", Image(decode=False))  # pyright: ignore[reportUnknownMemberType]  # datasets' feature union is partly untyped


def _keys(ds: HFDataset, rows: Iterable[int]) -> list[Key]:
    """(project_id, tile_x, tile_y) of the rows."""
    columns = _key_columns(ds, rows)
    return list(zip(columns["project_id"], columns["tile_x"], columns["tile_y"], strict=True))


class Tiles(Dataset[tuple[Tensor, Tensor]]):
    """One split, tile by tile. A sample is the image (STORE + 2 * recipe.SURROUND px a side, 3) uint8: the tile and the map around it that the split has, black elsewhere;
    and its target maps (4, S, S) uint8, both made on the fly."""

    def __init__(self, ds: HFDataset, indices: NDArray[np.intp], cfg: Config) -> None:
        if recipe.SURROUND and cfg.img_size != STORE:
            raise ValueError(f"the map around a tile is taken from the stored tiles: img-size must be {STORE}, not {cfg.img_size}")
        self.ds, self.indices, self.cfg = ds, indices, cfg
        self._labels = ds.select_columns(["tile_x", "tile_y", "labels"])  # no images: for the panoptic quality
        self.keys = _keys(ds, indices) if recipe.SURROUND else []
        # the tiles of the whole split, not only these: the neighbours of a tile may be outside the sample
        self.row_of = {key: row for row, key in enumerate(_keys(ds, range(len(ds))))} if recipe.SURROUND else {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        row = _row(self.ds, int(self.indices[i]))
        image = decode_image(row["image"]["bytes"], STORE)
        if recipe.SURROUND:
            image = self._with_surroundings(self.keys[i], image)
        targets = tile_targets(row["labels"], (row["tile_x"], row["tile_y"]), self.cfg.img_size, recipe.INTERIOR_MARGIN)
        return (
            torch.from_numpy(image),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(targets),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
        )

    def _with_surroundings(self, key: Key, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """The tile `key` (its `image`) with `recipe.SURROUND` px of the tiles around it that this split has, black where it has none: as the window of a training image sees them."""
        project, x, y = key
        side = STORE + 2 * recipe.SURROUND
        window = replace(tile_window((x, y)), side=side / STORE)
        images = {(x, y): image}
        for tile in window.tiles():
            if tile != (x, y) and (project, *tile) in self.row_of:
                images[tile] = decode_image(_row(self.ds, self.row_of[(project, *tile)])["image"]["bytes"], STORE)
        return render_image(window, images, side, STORE)

    def labels_of(self, first: int, count: int) -> list[tuple[Sequence[Label], TileXY]]:
        """The labels and the tile coordinates of tiles first .. first + count - 1 of this split."""
        rows = _label_columns(self._labels, self.indices[first : first + count])
        return [(labels, (x, y)) for labels, x, y in zip(rows["labels"], rows["tile_x"], rows["tile_y"], strict=True)]


class Context:
    """The tiles of a dataset again, from imagery twice as sharp (`build-context`): a SHARP x SHARP image for a key."""

    def __init__(self, ds: HFDataset) -> None:
        self.ds = ds
        self.rows = {key: row for row, key in enumerate(_keys(ds, range(len(ds))))}

    def image(self, key: Key) -> NDArray[np.uint8] | None:
        """The sharp image of a tile, or None when the project's imagery is no sharper than the tile."""
        row = self.rows.get(key)
        return None if row is None else decode_image(_row(self.ds, row)["image"]["bytes"], SHARP)


def surround_weights(size: int, surround: int, edge: float) -> NDArray[np.float32]:
    """(size, size) share of the loss of each pixel of an image with `surround` px of the map around its tile on every side: 1 on the tile, falling linearly with the distance from it
    (the larger of the two axes: square rings) to `edge` at the outermost pixels."""
    index = np.arange(size)
    beyond = np.maximum(np.maximum(surround - index, index + 1 - (size - surround)), 0)  # px past the tile along one axis
    ring = np.maximum.outer(beyond, beyond) if surround else np.zeros((size, size), np.int64)
    return (1 - (1 - edge) * ring / max(surround, 1)).astype(np.float32)


class Sample(NamedTuple):
    image: NDArray[np.uint8]  # (I, I, 3), I = cfg.input_px: the window and the map around it (`recipe.SURROUND` px on every side)
    targets: NDArray[np.uint8]  # (3, I, I)
    valid: NDArray[np.float32]  # (2, I, I), each pixel's share of the interior and vector loss: 1 where the window sees a tile, 0 elsewhere
    weights: NDArray[np.float32]  # (2,) the project's loss weights
    sharp: bool  # whether the image is from the context


class WindowedTiles(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    """One split as windows. A sample is a view of the map around a tile, drawn at random: shifted, zoomed in or out and
    rotated (`windows.Ranges`), made from the tile and its neighbours of the same project and split. Its image and targets are
    (S, S, 3) and (3, S, S) uint8, `valid` (2, S, S) tells where the window sees a tile, and `weights` (2,) is the project's."""

    def __init__(
        self,
        ds: HFDataset,
        indices: NDArray[np.intp],
        cfg: Config,
        ranges: Ranges,
        weights: dict[int, Weights],
        context: Context | None,
    ) -> None:
        self.ds = ds
        self.indices = indices
        self.cfg = cfg
        self.ranges = ranges
        self.weights = weights
        self.context = context
        self.keys = _keys(ds, indices)
        self.row_of = {key: int(row) for key, row in zip(self.keys, indices, strict=True)}  # the tiles a window may look at: this split's
        self._rng: np.random.Generator | None = None
        self._rng_pid = -1

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sample = self.sample(i, self.rng())
        return (
            torch.from_numpy(sample.image),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.targets),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.valid),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
            torch.from_numpy(sample.weights),  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves from_numpy partly unknown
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
        size = self.cfg.input_px
        around = replace(window, side=window.side * size / self.cfg.img_size)  # the same window with the map around it (`recipe.SURROUND` px on every side): its middle is `window`
        shown = {tile for tile in around.tiles() if (project, *tile) in self.row_of}
        rows: dict[TileXY, Row] = {tile: _row(self.ds, self.row_of[(project, *tile)]) for tile in shown}
        images, per_tile = self._images(project, rows, sharp)
        image = render_image(around, images, size, per_tile)
        labels = {tile: row["labels"] for tile, row in rows.items()}
        targets = window_targets(around, labels, size, recipe.INTERIOR_MARGIN)  # the model predicts the map around the window too, where there are labels
        weights = np.array(self.weights.get(project, NEUTRAL), np.float32)
        valid = valid_mask(around, shown, size) * surround_weights(size, recipe.SURROUND, recipe.SURROUND_EDGE_WEIGHT)  # less the further from the window
        return Sample(image, targets, valid, weights, per_tile == SHARP)

    def _images(self, project: int, rows: dict[TileXY, Row], sharp: bool) -> tuple[dict[TileXY, NDArray[np.uint8]], int]:
        """The images of the tiles in `rows` and their size. With `sharp`, the sharp images of the context, and for a tile that
        the context does not have the stored image scaled up; but when it has none of them, the stored images as they are."""
        if sharp and self.context is not None:
            sharper = {tile: self.context.image((project, *tile)) for tile in rows}
            if any(image is not None for image in sharper.values()):
                return {tile: image if image is not None else self._enlarged(rows[tile]) for tile, image in sharper.items()}, SHARP
        return {tile: decode_image(row["image"]["bytes"], STORE) for tile, row in rows.items()}, STORE

    @staticmethod
    def _enlarged(row: Row) -> NDArray[np.uint8]:
        return cv2.resize(decode_image(row["image"]["bytes"], STORE), (SHARP, SHARP), interpolation=cv2.INTER_LINEAR)  # pyright: ignore[reportReturnType]  # cv2 types its images as MatLike, whatever the dtype


def _indices(ds: HFDataset) -> NDArray[np.intp]:
    missing = [c for c in COLUMNS if c not in ds.column_names]
    if missing:
        raise ValueError(f"columns {missing} not in the dataset (it has {ds.column_names}): not the pipeline.layout format")
    return np.arange(len(ds))


def load_split(cfg: Config, split: str) -> Tiles:
    ds = _load(cfg, cfg.dataset, split, cfg.revision)
    return Tiles(ds, _indices(ds), cfg)


def load_windowed(cfg: Config, split: str) -> WindowedTiles:
    """The split for training (only `recipe.TRAIN_SPLIT`: the validation and test splits are never trained on): windows of cfg.shift, cfg.min_side, cfg.max_side and cfg.max_angle, with the loss weights of
    the project weights of the dataset's manifest and the sharp images of cfg.context, when it is given."""
    if split != recipe.TRAIN_SPLIT:
        raise ValueError(
            f"only the {recipe.TRAIN_SPLIT!r} split is trained on, not {split!r}: validation and test are what the models are measured on"
        )
    ds = _load(cfg, cfg.dataset, split, cfg.revision)
    weights = load_project_weights(cfg)
    context = (
        Context(concatenate_datasets([_load(cfg, source, "train", None) for source in cfg.context.split(",")])) if cfg.context else None
    )
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    return WindowedTiles(ds, _indices(ds), cfg, ranges, weights, context)


def _init_worker(_: int) -> None:
    faulthandler.enable()  # a segfault in a worker leaves a stack in the log
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def make_loader[T](tiles: Dataset[T], cfg: Config, shuffle: bool, seed: int | None = None) -> DataLoader[T]:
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
