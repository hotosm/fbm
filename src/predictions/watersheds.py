"""How the maps of a decoder become buildings: one `Watershed` per kind of decoder.

A watershed knows how many maps its decoder predicts, what it stores in the third channel of the prediction file, and how to find the buildings in the maps.
`ByDataset` picks the one that fits the weights it loads (`for_weights`). Add a kind by subclassing `Watershed`, decorating it with `@register_watershed` and
naming it in `kind_of`.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from inference import postprocess_legacy, postprocess_vector

if TYPE_CHECKING:
    from predictions.geo import Vectorised
    from predictions.regular import Settings as RegularSettings

type Batch = NDArray[np.float32]  # (B, outputs, S, S) sigmoid maps of a batch
type Tile = NDArray[np.float32]  # (outputs, S, S) sigmoid maps of one tile
type Labels = NDArray[np.int32]


def pool2(maps: Batch, how: str) -> Batch:
    """2x2 mean or max over the last two axes."""
    b, c, h, w = maps.shape
    blocks = maps.reshape(b, c, h // 2, 2, w // 2, 2)
    return blocks.max(axis=(3, 5)) if how == "max" else blocks.mean(axis=(3, 5), dtype=np.float32)


class Watershed(ABC):
    name: ClassVar[str]  # what the weights' kind is called
    outputs: ClassVar[int]  # maps the decoder predicts
    channel_names: ClassVar[
        dict[str, str]
    ] = {}  # what the viewer calls the stored channels that hold something else than their slot is named for
    code: ClassVar[Path]  # the file that finds the buildings, for the provenance

    @classmethod
    @abstractmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        """The watershed with the settings given as `NAME=VALUE`."""

    @abstractmethod
    def third_channel(self, maps: Batch) -> Batch:
        """The third channel to store, (B, 1, S / 2, S / 2), from the decoder's sigmoid maps (B, outputs, S, S)."""

    @abstractmethod
    def instances(self, maps: Tile) -> Labels:
        """Instance ids (0 = background) of one tile's maps, (outputs, S, S) float32 in [0, 1]. Runs in worker processes."""

    @abstractmethod
    def settings(self) -> dict[str, float]:
        """The settings `instances` runs with, for the manifest."""

    @abstractmethod
    def with_settings(self, settings: dict[str, float]) -> Self:
        """The same watershed with settings given by name (the keys of `settings()`), e.g. the `settings_used` of a model's postprocess.json."""

    def polygons(
        self,
        work: NDArray[np.uint8],
        x: int,
        y: int,
        simplify_px: float,
        regularise: "RegularSettings | None",
    ) -> "Vectorised":
        """One tile's polygons in lon/lat: `instances`, then the Rust vectoriser. A watershed that Rust can run whole overrides this."""
        from predictions.geo import vectorise

        maps = work.astype(np.float32) / np.float32(255)
        return vectorise(self.instances(maps), maps[0], x, y, simplify_px, regularise=regularise)


WATERSHEDS: dict[str, type[Watershed]] = {}


def register_watershed[T: Watershed](cls: type[T]) -> type[T]:
    assert cls.name not in WATERSHEDS, f"watershed {cls.name} is registered twice"
    WATERSHEDS[cls.name] = cls
    return cls


@register_watershed
class Contact(Watershed):
    """Interior, perimeter and the dams that keep touching buildings apart (the v0.0 and v0.1 models, v0.2-contact, the asymmetric-loss model)."""

    name, outputs, code = "contact", 3, Path(postprocess_legacy.__file__)

    def __init__(self, flow: postprocess_legacy.Settings = postprocess_legacy.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_legacy.Settings.from_pairs(pairs))

    def third_channel(self, maps: Batch) -> Batch:
        return pool2(maps[:, 2:3], "max")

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
    # the format has no channels for a vector: the third slot holds how hard it pulls, which peaks at a building's centre like a depth map
    channel_names: ClassVar[dict[str, str]] = {"contact": "vector pull"}

    def __init__(self, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_vector.Settings.from_pairs(pairs))

    def third_channel(self, maps: Batch) -> Batch:
        """1 minus the length of the vector, inside buildings; the square root spreads it out, so the weak pull of a dark roof still shows."""
        length = np.minimum(np.sqrt((maps[:, 2:3] * 2 - 1) ** 2 + (maps[:, 3:4] * 2 - 1) ** 2), 1)
        return pool2(np.sqrt((1 - length) * maps[:, :1]).astype(np.float32), "mean")

    def instances(self, maps: Tile) -> Labels:
        return postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], self.flow)

    def polygons(
        self,
        work: NDArray[np.uint8],
        x: int,
        y: int,
        simplify_px: float,
        regularise: "RegularSettings | None",
    ) -> "Vectorised":
        from predictions.geo import vectorise_maps

        return vectorise_maps(
            np.ascontiguousarray(work, np.uint8),
            x,
            y,
            self.flow,
            simplify_px,
            regularise,
        )  # instances and polygons in one go in Rust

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
