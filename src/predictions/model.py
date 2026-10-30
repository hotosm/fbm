"""`PredictionModel`: what an architecture or model type implements to get its predictions in the hub formats.

A model does three things, and the rest (reading tiles, batching, the worker processes, polygons, parts, the files, the manifest) is the same for all:

    predict    a batch of tiles -> its maps (what channels.parquet stores) and whatever the polygon step needs (`Prediction`)
    instances  one tile's polygon input -> a label map and a score map (`Instances`); runs in worker processes (the polygons are then made in Rust, `polygons`)
    provenance where the model comes from, for the manifest and the file metadata

Add a model by subclassing `PredictionModel` in `predictions/models/`, filling in the class attributes, and decorating it with `@register`; `generate-predictions <key>` then runs it.
"""

import argparse
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar, NamedTuple, Self

import numpy as np
from numpy.typing import NDArray

from predictions import regular
from predictions.format import CHANNELS, SIZE

if TYPE_CHECKING:
    from predictions.geo import Vectorised


type Work = NDArray[np.uint8 | np.float16 | np.float32]  # `Prediction.work`: whatever the model needs (`tta` keeps its dtype)


class Prediction(NamedTuple):
    channels: dict[str, NDArray[np.float32]]  # name -> (B, SIZE, SIZE) float32 in [0, 1]: the maps as stored, one per name in `PredictionModel.channels`
    work: Work  # (B, ...) what `instances` gets per tile: whatever it needs, as small as it can be (it is pickled to the worker processes)


class Instances(NamedTuple):
    labels: NDArray[np.int32]  # (grid, grid) int32, 0 = background, 1..n the buildings
    score: NDArray[np.float32]  # (grid, grid) float32: the polygon's score is the mean of this inside it


class PredictionModel(ABC):
    key: ClassVar[str]  # the name on the command line
    channels: ClassVar[tuple[str, ...]]  # the channels it stores, a subset of format.CHANNELS; a model without one leaves it out
    channel_names: ClassVar[dict[str, str]] = {}  # what the viewer calls a channel that holds something else than its slot is named for ({"contact": "vector pull"})
    grid: ClassVar[int] = SIZE  # px per side at which `instances` finds the buildings (the model's native output size)
    simplify_px: ClassVar[float] = 1.0  # polygon simplification in px of that grid: about 1 removes the staircase of a pixel outline
    vector_work: tuple[int, int] | None = None  # the x and y maps of a vector field in `Prediction.work` (axis 1, stored as (v + 1) / 2), which `predictions.tta` turns with the maps
    tta: int = 1  # copies of each tile whose maps are averaged (`generate-predictions --tta`, default 1; see predictions.tta)
    regularise: regular.Settings | None = None  # regular outlines (squared walls, round huts) instead of simplified pixel outlines: `generate-predictions` sets it with `--regularise`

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
        """(B, SIZE, SIZE, 3) uint8 RGB tiles -> `Prediction`."""

    @abstractmethod
    def instances(self, work: Work) -> Instances:
        """One tile of `Prediction.work` -> its instances. Runs in a worker process: numpy, scipy, skimage or opencv only, nothing that touches the GPU."""

    def polygons(self, work: Work, x: int, y: int) -> "Vectorised":
        """One tile of `Prediction.work` -> its polygons in lon/lat. Runs in a worker process. `instances`, then `geo.vectorise` (Rust); a model whose instances Rust can
        find too does it all there."""
        from predictions.geo import vectorise

        found = self.instances(work)
        return vectorise(found.labels, found.score, x, y, self.simplify_px, regularise=self.regularise)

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
