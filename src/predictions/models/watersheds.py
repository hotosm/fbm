"""How the maps of a by-dataset decoder become buildings: one `Watershed` per kind of decoder, chosen with `--watershed-version`.

A watershed knows how many maps its decoder predicts, what it stores in the third channel of the prediction file, and how to find the buildings in the maps.
Add a kind by subclassing `Watershed` and decorating it with `@register_watershed`.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict
from types import ModuleType
from typing import ClassVar, Self

import numpy as np

from inference import postprocess, postprocess_vector


class Watershed(ABC):
    name: ClassVar[str]  # the value of --watershed-version
    outputs: ClassVar[int]  # maps the decoder predicts
    channel_names: ClassVar[dict[str, str]] = {}  # what the viewer calls the stored channels that hold something else than their slot is named for
    module: ClassVar[ModuleType]  # the code that finds the buildings, for the provenance
    vectors: ClassVar[tuple[int, int] | None] = None  # the maps that are the x and y of a vector, if any

    @classmethod
    @abstractmethod
    def from_pairs(cls, pairs: list[str]) -> Self:
        """The watershed with the settings given as `NAME=VALUE`."""

    @abstractmethod
    def third_channel(self, maps):
        """The third channel to store, (B, 1, grid / 2, grid / 2), from the decoder's sigmoid maps (B, outputs, grid, grid)."""

    @abstractmethod
    def instances(self, maps: np.ndarray) -> np.ndarray:
        """Instance ids (0 = background) of one tile's maps, (outputs, grid, grid) float32 in [0, 1]. Runs in worker processes."""

    @abstractmethod
    def settings(self) -> dict[str, float]:
        """The settings `instances` runs with, for the manifest."""


WATERSHEDS: dict[str, type[Watershed]] = {}


def register_watershed(cls: type[Watershed]) -> type[Watershed]:
    assert cls.name not in WATERSHEDS, f"watershed {cls.name} is registered twice"
    WATERSHEDS[cls.name] = cls
    return cls


@register_watershed
class Contact(Watershed):
    """Interior, perimeter and the contact dams that keep touching buildings apart (the v0.0 and v0.1 models). Its settings are the constants of `inference.postprocess`."""

    name, outputs, module = "contact", 3, postprocess
    _SETTINGS = ("INTERIOR_THRESH", "CONTACT_THRESH", "FOOTPRINT_INTERIOR", "FOOTPRINT_BORDER", "FOOTPRINT_CONTACT", "MIN_INSTANCE_AREA", "SEAM_WEIGHT")

    @classmethod
    def from_pairs(cls, pairs: list[str]) -> Self:
        if pairs:
            raise SystemExit("the contact watershed has no settings to change (its constants are in inference/postprocess.py)")
        return cls()

    def third_channel(self, maps):
        import torch

        return torch.nn.functional.max_pool2d(maps[:, 2:3], 2)

    def instances(self, maps: np.ndarray) -> np.ndarray:
        return postprocess.instance_map(maps[0], maps[1], maps[2])

    def settings(self) -> dict[str, float]:
        return {k: getattr(postprocess, k) for k in self._SETTINGS}


@register_watershed
class Vector(Watershed):
    """Interior, perimeter and the vector from each pixel towards its building's centre, followed to find the buildings."""

    name, outputs, module = "vector", 4, postprocess_vector
    vectors: ClassVar[tuple[int, int] | None] = (2, 3)
    # the format has no channels for a vector: the third slot holds how hard it pulls, which peaks at a building's centre like a depth map
    channel_names: ClassVar[dict[str, str]] = {"contact": "vector pull"}

    def __init__(self, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT):
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: list[str]) -> Self:
        return cls(postprocess_vector.Settings.from_pairs(pairs))

    def third_channel(self, maps):
        """1 minus the length of the vector, inside buildings; the square root spreads it out, so the weak pull of a dark roof still shows."""
        import torch

        length = ((maps[:, 2:3] * 2 - 1) ** 2 + (maps[:, 3:4] * 2 - 1) ** 2).sqrt().clamp(max=1)
        return torch.nn.functional.avg_pool2d(((1 - length) * maps[:, :1]).sqrt(), 2)

    def instances(self, maps: np.ndarray) -> np.ndarray:
        return postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], self.flow)

    def settings(self) -> dict[str, float]:
        return asdict(self.flow)
