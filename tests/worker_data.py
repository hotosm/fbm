"""Synthetic tiles for the tests of the training worker: labels, a dataset in the pipeline.layout format, and a ViT stand-in."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import torch
import torch.nn.functional as F
from hot_worker.model import DIM, REGISTERS
from hot_worker.targets import tile_lat, tile_lon
from shapely import wkb
from torch import nn

SIZE = 64  # px of the target maps in the tests
TILE = (300000, 200000)


def label_box(x0: float, y0: float, x1: float, y1: float, tile: tuple[int, int] = TILE) -> dict[str, bytes]:
    """A rectangle given in pixels of a SIZE x SIZE tile image (y down), as a label: WKB in lon/lat."""
    west, east = tile_lon(tile[0]), tile_lon(tile[0] + 1)
    north, south = tile_lat(tile[1]), tile_lat(tile[1] + 1)

    def lonlat(x: float, y: float) -> tuple[float, float]:
        return west + x / SIZE * (east - west), north + y / SIZE * (south - north)

    box = shapely.Polygon([lonlat(x0, y0), lonlat(x1, y0), lonlat(x1, y1), lonlat(x0, y1)])
    return {"geometry": wkb.dumps(box)}


def jpeg(seed: int, size: int = 256) -> bytes:
    """A noisy tile image."""
    image = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


def write_split(folder: Path, split: str, tiles: int, project_id: int = 1) -> None:
    """A split of `tiles` tiles in a row, each with two buildings, as tiles/<split>-00000.parquet."""
    folder.mkdir(parents=True, exist_ok=True)
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    label = pa.struct([("geometry", pa.binary())])
    rows = {"project_id": [], "tile_x": [], "tile_y": [], "image": [], "labels": []}
    for i in range(tiles):
        x, y = TILE[0] + i, TILE[1]
        rows["project_id"].append(project_id)
        rows["tile_x"].append(x)
        rows["tile_y"].append(y)
        rows["image"].append({"bytes": jpeg(i), "path": None})
        rows["labels"].append([label_box(4, 4, 28, 28, (x, y)), label_box(36, 36, 60, 60, (x, y))])
    schema = pa.schema(
        [("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("image", image), ("labels", pa.list_(label))]
    )
    pq.write_table(pa.table(rows, schema=schema), folder / f"{split}-00000.parquet")


class FakeVit(nn.Module):
    """Stands in for the DINOv3 ViT, which is gated: hidden states of the right shape, computed from the pixels."""

    def __init__(self, grid: int) -> None:
        super().__init__()
        self.grid = grid
        self.norm = nn.LayerNorm(DIM)
        self.project = nn.Linear(3, DIM)
        self.requires_grad_(False)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> SimpleNamespace:
        pooled = F.adaptive_avg_pool2d(pixel_values.float(), self.grid).flatten(2).transpose(1, 2)  # (B, grid * grid, 3)
        tokens = self.project(pooled)
        special = torch.zeros(len(tokens), 1 + REGISTERS, DIM)  # the class token and the registers
        return SimpleNamespace(hidden_states=[torch.cat([special, tokens], 1)] * 13)
