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

from inference import postprocess_distance, postprocess_edt, postprocess_legacy, postprocess_vector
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
    tunable: ClassVar[
        tuple[str, ...]
    ]  # the settings the sweep moves: probabilities and counts (lengths and areas in px are scaled with the map)
    keep_rule: ClassVar[bool] = (
        False  # whether the sweep also fits a rule that keeps or drops small instances (needs the features of `postprocess_vector`)
    )
    channel_names: ClassVar[
        dict[str, str]
    ] = {}  # what the viewer calls the stored channels that hold something else than their slot is named for
    code: ClassVar[Path]  # the file that finds the buildings, for the provenance

    @classmethod
    @abstractmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        """The watershed with the settings given as `NAME=VALUE`."""

    def stored(self, maps: Batch, size: int = SIZE) -> Batch:
        """The channels to store, (B, outputs, size, size), from the decoder's sigmoid maps (B, outputs, S, S): `size` is SIZE for a tile, more for a window with the map around it."""
        return np.concatenate([pool(maps[:, i : i + 1], how, size) for i, how in enumerate(self.pooling)], axis=1)

    def decoded(self, stored: NDArray[np.float32], size: int) -> NDArray[np.uint8]:
        """What `instances` sees of stored channels (C, s, s) in [0, 1]: each enlarged to (size, size) px by bilinear interpolation, as 8 bit."""
        enlarged = enlarge(stored, size // stored.shape[-1])
        return np.clip(np.rint(enlarged * 255), 0, 255).astype(np.uint8)

    @abstractmethod
    def instances(self, maps: Tile) -> Labels:
        """Instance ids (0 = background) of one tile's maps, (outputs, S, S) float32 in [0, 1]. Runs in worker processes."""

    @abstractmethod
    def at_size(self, size: int) -> Self:
        """The default settings of this kind for maps of `size` px (the lengths and areas in px scaled from the 512 px the settings are written for)."""

    def has_keep_rule(self) -> bool:
        return self.keep_rule

    def thresholds(self) -> dict[str, float]:
        """The current values of the settings the sweep moves."""
        return {name: self.settings()[name] for name in self.tunable}

    @abstractmethod
    def in_model_px(self, thresholds: dict[str, float], own: int, grid: int) -> dict[str, float]:
        """Settings found on maps of `grid` px, in px of the model's own maps of `own` px (what `--threshold` takes: the model scales them to the grid itself)."""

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
    tunable = ("interior_thresh", "contact_thresh", "footprint_interior", "footprint_border", "footprint_contact", "min_instance_area")

    def __init__(self, flow: postprocess_legacy.Settings = postprocess_legacy.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_legacy.Settings.from_pairs(pairs))

    def instances(self, maps: Tile) -> Labels:
        return postprocess_legacy.contact_instances(maps[0], maps[1], maps[2], self.flow)

    def at_size(self, size: int) -> Self:
        if size != 512:
            raise ValueError(f"the settings of the {self.name} watershed are for 512 px maps, not {size}")
        return type(self)()

    def in_model_px(self, thresholds: dict[str, float], own: int, grid: int) -> dict[str, float]:
        return dict(thresholds)  # the settings are probabilities and an area that the model applies on the grid as they are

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
    tunable = ("depth_seed", "footprint_depth", "footprint_interior", "footprint_border", "min_instance_area")

    def instances(self, maps: Tile) -> Labels:
        return postprocess_legacy.depth_instances(maps[0], maps[1], maps[2], self.flow)


@register_watershed
class Vector(Watershed):
    """Interior, perimeter and the vector from each pixel towards its building's centre, followed to find the buildings (v0.2-vector and every model since)."""

    name, outputs, code = "vector", 4, Path(postprocess_vector.__file__)
    channels = ("mask", "boundary", "vector_x", "vector_y")
    pooling = ("mean", "max", "mean", "mean")
    vector = ("vector_x", "vector_y")
    tunable = postprocess_vector.TUNABLE
    keep_rule = True

    def __init__(self, flow: postprocess_vector.Settings = postprocess_vector.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_vector.Settings.from_pairs(pairs))

    def split(self, maps: Tile) -> tuple[NDArray[np.float32], NDArray[np.float32] | None, NDArray[np.float32]]:
        """One tile's maps as `postprocess_vector` takes them: the interior, the perimeter (none without that map) and the vector."""
        return maps[0], maps[1], maps[2:4]

    def instances(self, maps: Tile) -> Labels:
        return postprocess_vector.instance_map(*self.split(maps), self.flow)

    def at_size(self, size: int) -> Self:
        return type(self)(postprocess_vector.DEFAULT.scaled(size))

    def in_model_px(self, thresholds: dict[str, float], own: int, grid: int) -> dict[str, float]:
        base = postprocess_vector.DEFAULT
        scaled = replace(base, **{name: type(getattr(base, name))(value) for name, value in thresholds.items()}).scaled(own, grid)
        return {name: getattr(scaled, name) for name in thresholds}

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
class InteriorVector(Vector):
    """Interior and the vector, without the perimeter map (v1.1-b on): the building domain is the interior alone."""

    name, outputs = "interior-vector", 3
    channels = ("mask", "vector_x", "vector_y")
    pooling = ("mean", "mean", "mean")
    tunable = postprocess_vector.TUNABLE_WITHOUT_BORDER

    def split(self, maps: Tile) -> tuple[NDArray[np.float32], NDArray[np.float32] | None, NDArray[np.float32]]:
        return maps[0], None, maps[1:3]


class Own(Watershed):
    """A watershed for a model that stores its maps as they come (at SIZE px) and finds the buildings from them with a few settings of its own: the references."""

    pooling = ("mean", "mean", "mean")

    def at_size(self, size: int) -> Self:
        if size != SIZE:
            raise ValueError(f"the {self.name} watershed works on {SIZE} px maps, not {size}")
        return self  # the settings are those of the model: published, or tuned

    def in_model_px(self, thresholds: dict[str, float], own: int, grid: int) -> dict[str, float]:
        if own != grid:
            raise ValueError(f"the {self.name} watershed works on the model's own maps, {own} px, not {grid}")
        return dict(thresholds)


@register_watershed
class Distance(Own):
    """Mask, boundary and a signed distance (dinov3-hot v5), stored as (d + 1) / 2: seeds at the maxima of the distance."""

    name, outputs, code = "distance", 3, Path(postprocess_distance.__file__)
    channels = ("mask", "boundary", "distance")
    tunable = postprocess_distance.TUNABLE

    def __init__(self, flow: postprocess_distance.Settings = postprocess_distance.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_distance.Settings.from_pairs(pairs))

    def instances(self, maps: Tile) -> Labels:
        return postprocess_distance.instance_map(maps[0], maps[2] * 2 - 1, self.flow)

    def settings(self) -> dict[str, float]:
        return asdict(self.flow)

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(replace(self.flow, **{k: type(getattr(self.flow, k))(v) for k, v in settings.items()}))


@register_watershed
class Edt(Own):
    """Mask, a normalised distance transform and boundary (the U-Net of nilsho01): seeds where the distance is high."""

    name, outputs, code = "edt", 3, Path(postprocess_edt.__file__)
    channels = ("mask", "distance", "boundary")
    tunable = postprocess_edt.TUNABLE

    def __init__(self, flow: postprocess_edt.Settings = postprocess_edt.DEFAULT) -> None:
        self.flow = flow

    @classmethod
    def from_pairs(cls, pairs: Sequence[str]) -> Self:
        return cls(postprocess_edt.Settings.from_pairs(pairs))

    def instances(self, maps: Tile) -> Labels:
        return postprocess_edt.instance_map(maps[0], maps[1], self.flow)

    def settings(self) -> dict[str, float]:
        return asdict(self.flow)

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(replace(self.flow, **{k: type(getattr(self.flow, k))(v) for k, v in settings.items()}))


def kind_of(output_text: str) -> str:
    """The watershed a decoder needs, from the `output` line of its model card ("3 channels at 512 px: interior seeds, building perimeter, contact dams (sigmoid)"):
    contact dams, a depth, the vector without the perimeter ("no border", `training.hot_worker.model.OUTPUT`), or (when it names none of these) the vector
    with the perimeter of the models from v0.2-vector up to v1.1-b."""
    text = output_text.lower()
    if "no border" in text:
        return InteriorVector.name
    return Contact.name if "contact" in text else Depth.name if "depth" in text else Vector.name
