"""Synthetic tiles for the tests of the training worker: labels, a dataset in the pipeline.layout format, and an encoder stand-in."""

import itertools
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import torch
import torch.nn.functional as F
from hot_worker.config import ENCODER_DIM, STAGE_DIMS
from hot_worker.model import REGISTERS, Layer, Layers
from hot_worker.preprocess import Label, tile_lat, tile_lon
from torch import nn

SIZE = 64  # px of the target maps in the tests
TILE = (300000, 200000)
_ids = itertools.count(1)


class StoredLabel(Label):
    """A label as the dataset stores it: with the flag that says its geometry was cut at the tile edge."""

    is_clipped: bool


type Tile = tuple[int, int, list[StoredLabel]]  # tile_x, tile_y, its labels

IMAGE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
LABEL = pa.struct([("osm_id", pa.int64()), ("geometry", pa.binary()), ("is_clipped", pa.bool_())])


def tile_polygon(x0: float, y0: float, x1: float, y1: float, tile: tuple[int, int]) -> shapely.Polygon:
    """A rectangle given in pixels of a SIZE x SIZE image of `tile` (y down; it may reach into the next tiles), in lon/lat."""

    def lonlat(px: float, py: float) -> tuple[float, float]:
        return tile_lon(tile[0] + px / SIZE), tile_lat(tile[1] + py / SIZE)

    return shapely.Polygon([lonlat(x0, y0), lonlat(x1, y0), lonlat(x1, y1), lonlat(x0, y1)])


def label_box(x0: float, y0: float, x1: float, y1: float, tile: tuple[int, int] = TILE, osm_id: int | None = None) -> StoredLabel:
    """A rectangle given in pixels of the tile image, as a label of that tile: WKB in lon/lat."""
    return {
        "osm_id": next(_ids) if osm_id is None else osm_id,
        "geometry": shapely.to_wkb(tile_polygon(x0, y0, x1, y1, tile)),
        "is_clipped": False,
    }


def clipped_labels(
    x0: float, y0: float, x1: float, y1: float, anchor: tuple[int, int], tiles: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], StoredLabel]:
    """One building given in the pixels of the `anchor` tile, as the pieces that each of `tiles` holds, the way the dataset cuts them."""
    building, osm_id = tile_polygon(x0, y0, x1, y1, anchor), next(_ids)
    pieces: dict[tuple[int, int], StoredLabel] = {}
    for x, y in tiles:
        piece = shapely.intersection(building, tile_polygon(0, 0, SIZE, SIZE, (x, y)))
        if not piece.is_empty and piece.area > 0:
            pieces[(x, y)] = {"osm_id": osm_id, "geometry": shapely.to_wkb(piece), "is_clipped": True}
    return pieces


def jpeg(seed: int, size: int = 256) -> bytes:
    """A noisy tile image."""
    image = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


def solid(color: tuple[int, int, int], size: int = 256) -> bytes:
    """A tile image of one colour (RGB), as a JPEG."""
    image = np.empty((size, size, 3), np.uint8)
    image[:] = color[::-1]  # OpenCV writes BGR
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()


def write_tiles(folder: Path, name: str, rows: Sequence[tuple[int, int, int, bytes, list[StoredLabel]]]) -> None:
    """<folder>/tiles/<name>-00000.parquet with (project_id, tile_x, tile_y, image, labels) rows, which is how the dataset is laid out."""
    (folder / "tiles").mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "project_id": pa.array([r[0] for r in rows], pa.int32()),
            "tile_x": pa.array([r[1] for r in rows], pa.int32()),
            "tile_y": pa.array([r[2] for r in rows], pa.int32()),
            "image": pa.array([{"bytes": r[3], "path": None} for r in rows], IMAGE),
            "labels": pa.array([r[4] for r in rows], pa.list_(LABEL)),
        }
    )
    pq.write_table(table, folder / "tiles" / f"{name}-00000.parquet")


def write_split(folder: Path, split: str, tiles: int, project_id: int = 1) -> None:
    """A split of `tiles` tiles in a row, each with two buildings."""
    rows: list[tuple[int, int, int, bytes, list[StoredLabel]]] = []
    for i in range(tiles):
        x, y = TILE[0] + i, TILE[1]
        rows.append(
            (project_id, x, y, jpeg(i), [label_box(4.25, 4.25, 28.25, 28.25, (x, y)), label_box(36.25, 36.25, 60.25, 60.25, (x, y))])
        )  # off the pixel grid: an edge on it puts the first pixel centre inside exactly at the interior margin (0.5), and a rounding error decides
    write_tiles(folder, split, rows)


class FakeHidden:
    """What a ViT call returns: the hidden states of its layers."""

    def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
        self.hidden_states = hidden_states


class FakeLayers:
    """The transformer blocks of the ViT, of which the stand-in has none."""

    layer: Sequence[Layer] = ()


class FakeVit(nn.Module):
    """Stands in for the DINOv3 ViT-L, which is gated: hidden states of the right shape, computed from the pixels."""

    dtype = torch.float32

    def __init__(self, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.model: Layers = FakeLayers()
        self.norm = nn.LayerNorm(ENCODER_DIM)
        self.project = nn.Linear(3, ENCODER_DIM)
        self.requires_grad_(False)

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("the stand-in has no blocks to feed")

    def rope_embeddings(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("the stand-in has no blocks to feed")

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> FakeHidden:
        pooled = F.adaptive_avg_pool2d(pixel_values.float(), self.grid).flatten(2).transpose(1, 2)  # (B, grid * grid, 3)
        tokens = self.project(pooled)
        special = torch.zeros(len(tokens), 1 + REGISTERS, ENCODER_DIM)  # the class token and the registers
        return FakeHidden((torch.cat([special, tokens], 1),) * 25)


class FakeConvNet(nn.Module):
    """Stands in for the DINOv3 ConvNeXt-T, which is gated: the image and then four stages of the right shapes, computed from the pixels. Trainable, as the
    real one is in a run."""

    dtype = torch.float32

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.ModuleList(nn.Conv2d(3, dim, 1) for dim in reversed(STAGE_DIMS))  # the shallowest stage first, as in transformers

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> FakeHidden:
        stages = tuple(
            project(F.avg_pool2d(pixel_values.float(), stride)) for project, stride in zip(self.project, (4, 8, 16, 32), strict=True)
        )
        return FakeHidden((pixel_values, *stages))
