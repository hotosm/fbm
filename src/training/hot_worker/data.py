"""The tiles of a split: images and target maps, made in loader processes."""

import faulthandler
from collections.abc import Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset as HFDataset
from datasets import Image, load_dataset
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .config import Config
from .targets import Label, TileXY, rasterise

STORE = 256  # tiles are kept at this size, the native one, and scaled up on the GPU: a quarter of the bytes through the loader
COLUMNS = ("tile_x", "tile_y", "image", "labels")


def decode_image(data: bytes) -> np.ndarray:
    """A JPEG or PNG -> (STORE, STORE, 3) uint8 RGB."""
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("a tile image could not be decoded")
    image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if image.shape[:2] != (STORE, STORE):
        image = cv2.resize(image, (STORE, STORE), interpolation=cv2.INTER_LINEAR)
    return image


class Tiles(Dataset[tuple[Tensor, Tensor]]):
    """One split. A sample is the image (STORE, STORE, 3) uint8 and its target maps (4, S, S) uint8, both made on the fly."""

    def __init__(self, ds: HFDataset, indices: np.ndarray, cfg: Config) -> None:
        self.ds, self.indices, self.cfg = ds, indices, cfg
        self._labels = ds.select_columns(["tile_x", "tile_y", "labels"])  # no images: for the panoptic quality

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        row = self.ds[int(self.indices[i])]
        image = decode_image(row["image"]["bytes"])
        targets = rasterise(
            row["labels"],
            (row["tile_x"], row["tile_y"]),
            self.cfg.img_size,
            self.cfg.border_radius,
            self.cfg.interior_margin,
        )
        return torch.from_numpy(image), torch.from_numpy(targets)

    def labels_of(self, first: int, count: int) -> list[tuple[Sequence[Label], TileXY]]:
        """The labels and the tile coordinates of tiles first .. first + count - 1 of this split."""
        rows = self._labels[[int(i) for i in self.indices[first : first + count]]]
        return [(labels, (x, y)) for labels, x, y in zip(rows["labels"], rows["tile_x"], rows["tile_y"], strict=True)]


def load_split(cfg: Config, split: str) -> Tiles:
    ds = load_dataset(cfg.dataset, split=split, revision=cfg.revision, cache_dir=str(cfg.work / "hf"))
    missing = [c for c in COLUMNS if c not in ds.column_names]
    if missing:
        raise ValueError(f"columns {missing} not in the dataset (it has {ds.column_names}): not the pipeline.layout format")
    count = min(len(ds), cfg.limit) if cfg.limit else len(ds)
    return Tiles(ds.cast_column("image", Image(decode=False)), np.arange(count), cfg)


def _init_worker(_: int) -> None:
    faulthandler.enable()  # a segfault in a worker leaves a stack in the log
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def make_loader(tiles: Tiles, cfg: Config, shuffle: bool, seed: int | None = None) -> DataLoader[tuple[Tensor, Tensor]]:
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
    """(B, STORE, STORE, 3) uint8 on the device -> (B, 3, size, size) float in [0, 1], bilinear like cv2.INTER_LINEAR."""
    x = images.permute(0, 3, 1, 2).float() / 255
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
