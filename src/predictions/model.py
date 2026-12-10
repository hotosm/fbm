"""`PredictionModel`: what an architecture or model type implements to get its predictions in the hub formats.

A model does three things, and the rest (reading tiles, batching, the worker processes, polygons, parts, the files, the manifest) is the same for all:

    predict    a batch of tiles -> its maps, the channels that channels.parquet stores (`Prediction`)
    instances  the stored channels of one tile, decoded -> a label map and a score map (`Instances`); runs in worker processes (then the buildings are outlined)
    provenance where the model comes from, for the manifest and the file metadata

The polygons are made from the stored channels only (4 bit, SIZE px, with the neighbours of the tile around it), never from anything the model knew and the files do not, so anyone can make the same polygons
again from the files.

Add a model by subclassing `PredictionModel` in `predictions/models/`, filling in the class attributes, and decorating it with `@register`; `generate-predictions <key>` then runs it.
"""

import argparse
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from predictions import regular
from predictions.format import CHANNELS, SIZE
from predictions.watersheds import Watershed

type Maps = NDArray[
    np.float32
]  # (C, S, S) the stored channels of one tile decoded to [0, 1], in the order of `PredictionModel.channels`; S is SIZE plus the neighbours around the tile, if any


def add_threshold_argument(parser: argparse.ArgumentParser) -> None:
    """The `--threshold NAME=VALUE` option of a model whose buildings are found with settings: a sweep's result, or by hand. Without it the model's published settings are used."""
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a setting of the postprocessing, e.g. footprint_interior=0.38; repeat for several. Without it the model's published settings are used",
    )


def thresholds_of(pairs: Sequence[str]) -> dict[str, float]:
    """The `NAME=VALUE` pairs of `--threshold` by lower-case name."""
    return {k.strip().lower(): float(v) for k, v in (pair.split("=") for pair in pairs)}


class Prediction(NamedTuple):
    channels: dict[
        str, NDArray[np.float32]
    ]  # name -> (B, S, S) float32 in [0, 1]: the maps as stored, one per name in `PredictionModel.channels`; S is SIZE for a model's own output


class Instances(NamedTuple):
    labels: NDArray[np.int32]  # (S * grid / SIZE, same) int32, 0 = background, 1..n the buildings
    score: NDArray[np.float32]  # the same shape, float32: the polygon's score is the mean of this inside it


class PredictionModel(ABC):
    key: ClassVar[str]  # the name on the command line
    channels: tuple[str, ...]  # the channels it stores, a subset of format.CHANNELS, in the order `predict` and `instances` use
    channel_names: dict[
        str, str
    ] = {}  # what the viewer calls a channel that holds something else than its slot is named for ({"contact": "vector pull"})
    grid: int = SIZE  # px per side of a tile at which `instances` finds the buildings
    out_size: int = SIZE  # px per side of the maps the network itself predicts (before they are reduced to SIZE for the file)
    surround: int = 0  # px of the map around a tile on every side that `predict` takes with it and predicts maps for (v1.1-e): its windows are SIZE + 2 * surround px, merged with the neighbours' (`strided.StridedStream`)
    watershed: Watershed  # how the buildings are found, with the settings that a sweep moves (`predictions.watersheds`)
    simplify_px: float = 1.0  # polygon simplification in px of that grid: about 1 removes the staircase of a pixel outline (of a 512 px grid: `ByDataset` scales it to its own)
    vector_channels: tuple[str, str] | None = None  # the x and y channels of a vector field, which `predictions.tta` turns with the maps
    tta: int = 1  # copies of each tile whose maps are averaged (`generate-predictions --tta`, default 1; see predictions.tta)
    regularise: regular.Settings | None = (
        None  # regular outlines (squared walls, round huts) instead of simplified pixel outlines: `generate-predictions` sets it with `--regularise`
    )

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """The command-line options of this model."""

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls()

    @abstractmethod
    def load(self, device: str | None = None) -> None:
        """Import what the model needs and load its weights. Called once, in the main process, after the worker processes exist, so import torch and friends here, not at module level."""

    @abstractmethod
    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        """(B, W, W, 3) uint8 RGB tiles, W = SIZE + 2 * surround: each with the map around it when the model takes some -> `Prediction` of (B, W, W) channels."""

    @abstractmethod
    def instances(self, maps: Maps) -> Instances:
        """The decoded stored channels of one tile (with its neighbours' around them, when it has any) -> its instances, at `grid` px per tile side. Runs in a worker process: numpy, scipy,
        skimage or opencv only, nothing that touches the GPU."""

    @abstractmethod
    def provenance(self) -> dict[str, str]:
        """`repo` and `revision` of the model (a hub repo, or a git repo), `description`, and `postprocess`, how `instances` works with its settings, as text."""

    def check(self) -> None:
        assert self.channels and set(self.channels) <= set(CHANNELS), f"{self.key}: channels must be a non-empty subset of {CHANNELS}"


REGISTRY: dict[str, type[PredictionModel]] = {}


def register[T: PredictionModel](cls: type[T]) -> type[T]:
    """Class decorator: make the model available under `cls.key`."""
    assert cls.key not in REGISTRY, f"model {cls.key} is registered twice"
    REGISTRY[cls.key] = cls
    return cls
