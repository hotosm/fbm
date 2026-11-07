"""How the maps of a decoder become buildings: one `Watershed` per kind of decoder.

A watershed knows how many maps its decoder predicts, which channels of the prediction file they are stored as (and how they are reduced to SIZE px), and how to find the buildings in the
decoded channels. The files hold all the decoder's maps, so the buildings can be found again from them.
`ByDataset` picks the one that fits the weights it loads (`for_weights`). Add a kind by subclassing `Watershed`, decorating it with `@register_watershed` and
naming it in `kind_of`.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from inference import postprocess_legacy, postprocess_vector
from predictions.format import SIZE

type Batch = NDArray[np.float32]  # (B, outputs, S, S) sigmoid maps of a batch
type Tile = NDArray[np.float32]  # (outputs, S, S) sigmoid maps of one tile
type Labels = NDArray[np.int32]


def pool(maps: Batch, how: str, size: int = SIZE) -> Batch:
    """The mean or max of blocks over the last two axes, down to `size` px."""
    b, c, h, _ = maps.shape
    f = h // size
    blocks = maps.reshape(b, c, size, f, size, f)
    return blocks.max(axis=(3, 5)) if how == "max" else blocks.mean(axis=(3, 5), dtype=np.float32)


def enlarge(maps: NDArray[np.float32], factor: int) -> NDArray[np.float32]:
    """(C, h, w) maps enlarged `factor` times by bilinear interpolation with the pixels' centres half a pixel in, the edge pixels repeated (OpenCV's INTER_LINEAR, torch's align_corners=False)."""
    if factor == 1:
        return maps
    out: NDArray[np.float32] = maps
    for axis in (-2, -1):
        n = out.shape[axis]
        at: NDArray[np.float64] = (np.arange(n * factor, dtype=np.float64) + 0.5) / factor - 0.5
        low = np.floor(at).astype(np.intp)
        t = np.asarray(at - low, np.float32)
        first: NDArray[np.float32] = np.take(out, np.clip(low, 0, n - 1), axis=axis)
        second: NDArray[np.float32] = np.take(out, np.clip(low + 1, 0, n - 1), axis=axis)
        shape = [1] * out.ndim
        shape[axis] = -1
        out = np.asarray(first * (1 - t).reshape(shape) + second * t.reshape(shape), np.float32)
    return out


class Watershed(ABC):
    name: ClassVar[str]  # what the weights' kind is called
    outputs: ClassVar[int]  # maps the decoder predicts
    channels: ClassVar[tuple[str, ...]]  # the channels each of them is stored as (format.CHANNELS), in order
    pooling: ClassVar[tuple[str, ...]]  # how each is reduced to SIZE px: "mean", or "max" for thin lines
    vector: ClassVar[tuple[str, str] | None] = None  # the x and y channels, when two of them are a vector field
    channel_names: ClassVar[
        dict[str, str]
    ] = {}  # what the viewer calls the stored channels that hold something else than their slot is named for
    code: ClassVar[Path]  # the file that finds the buildings, for the provenance

    @classmethod
    @abstractmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        """The watershed with the settings given as `NAME=VALUE`."""

    def stored(self, maps: Batch) -> Batch:
        """The channels to store, (B, outputs, SIZE, SIZE), from the decoder's sigmoid maps (B, outputs, S, S)."""
        return np.concatenate([pool(maps[:, i : i + 1], how) for i, how in enumerate(self.pooling)], axis=1)

    def decoded(self, stored: NDArray[np.float32], size: int) -> NDArray[np.uint8]:
        """What `instances` sees of stored channels (C, s, s) in [0, 1]: each enlarged to (size, size) px by bilinear interpolation, as 8 bit."""
        enlarged = enlarge(stored, size // stored.shape[-1])
        return np.clip(np.rint(enlarged * 255), 0, 255).astype(np.uint8)

    @abstractmethod
    def instances(self, maps: Tile) -> Labels:
        """Instance ids (0 = background) of one tile's maps, (outputs, S, S) float32 in [0, 1]. Runs in worker processes."""

    @abstractmethod
    def settings(self) -> dict[str, float]:
        """The settings `instances` runs with, for the manifest."""

    @abstractmethod
    def with_settings(self, settings: dict[str, float]) -> Self:
        """The same watershed with settings given by name (the keys of `settings()`), e.g. the `settings_used` of a model's postprocess.json."""


WATERSHEDS: dict[str, type[Watershed]] = {}


def register_watershed[T: Watershed](cls: type[T]) -> type[T]:
    assert cls.name not in WATERSHEDS, f"watershed {cls.name} is registered twice"
    WATERSHEDS[cls.name] = cls
    return cls


@register_watershed
class Contact(Watershed):
    """Interior, perimeter and the dams that keep touching buildings apart (the v0.0 and v0.1 models, v0.2-contact, the asymmetric-loss model)."""

    name, outputs, code = "contact", 3, Path(postprocess_legacy.__file__)
    channels = ("mask", "boundary", "contact")
    pooling = ("mean", "max", "max")

    def __init__(self, flow: postprocess_legacy.Settings = postprocess_legacy.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_legacy.Settings.from_pairs(pairs))

    def instances(self, maps: Tile) -> Labels:
        return postprocess_legacy.contact_instances(maps[0], maps[1], maps[2], self.flow)

    def settings(self) -> dict[str, float]:
        return asdict(self.flow)

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(
            replace(
                self.flow,
                **{k: type(getattr(self.flow, k))(v) for k, v in settings.items()},
            )
        )


@register_watershed
class Depth(Contact):
    """Interior, perimeter and the depth of each building (v0.2-depth): its distance to the outline, 1 at the centre."""

    name = "depth"

    def instances(self, maps: Tile) -> Labels:
        return postprocess_legacy.depth_instances(maps[0], maps[1], maps[2], self.flow)


@register_watershed
class Vector(Watershed):
    """Interior, perimeter and the vector from each pixel towards its building's centre, followed to find the buildings (v0.2-vector and every model since)."""

    name, outputs, code = "vector", 4, Path(postprocess_vector.__file__)
    channels = ("mask", "boundary", "vector_x", "vector_y")
    pooling = ("mean", "max", "mean", "mean")
    vector = ("vector_x", "vector_y")

    def __init__(self, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_vector.Settings.from_pairs(pairs))

    def instances(self, maps: Tile) -> Labels:
        return postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], self.flow)

    def settings(self) -> dict[str, float]:
        return asdict(self.flow)

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(
            replace(
                self.flow,
                **{k: type(getattr(self.flow, k))(v) for k, v in settings.items()},
            )
        )


def kind_of(output_text: str) -> str:
    """The watershed a decoder needs, from the `output` line of its model card ("3 channels at 512 px: interior seeds, building perimeter, contact dams (sigmoid)"):
    contact dams, a depth, or (when it names neither) the vector of every model since v0.2-vector."""
    text = output_text.lower()
    return Contact.name if "contact" in text else Depth.name if "depth" in text else Vector.name
