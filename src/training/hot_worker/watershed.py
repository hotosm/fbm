"""The watershed as the training's sweeps see it: something that finds the buildings in a tile's maps with settings, and says which settings are worth moving.

`predictions.watersheds` has one class for each kind of decoder and fits this protocol; the worker does not import it (it is the pod's own package), and trains the vector one
without the perimeter map, `VectorWatershed`, so the validation of a run and the sweep after it need nothing else.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import ClassVar, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from postprocess_vector import DEFAULT, TUNABLE_WITHOUT_BORDER, Settings, instance_map

type Map = NDArray[np.float32]
type Split = tuple[Map, Map | None, Map]  # the interior (S, S), the perimeter (S, S) or none, the vector (2, S, S)


class Watershed(Protocol):
    def has_keep_rule(self) -> bool:
        """Whether the sweep also fits a rule for the small instances."""
        ...

    def instances(self, maps: NDArray[np.float32]) -> NDArray[np.int32]:
        """Instance ids (0 = background) of one tile's maps (outputs, S, S) in [0, 1]."""
        ...

    def at_size(self, size: int) -> Self:
        """The default settings for maps of `size` px."""
        ...

    def with_settings(self, settings: dict[str, float]) -> Self:
        """The same watershed with these settings changed."""
        ...

    def thresholds(self) -> dict[str, float]:
        """The current values of the settings the sweep moves."""
        ...


@runtime_checkable
class Flowing(Watershed, Protocol):
    """A watershed whose settings are those of `postprocess_vector`, which has the keep rule."""

    flow: Settings

    def split(self, maps: NDArray[np.float32]) -> Split:
        """One tile's maps (outputs, S, S) as `postprocess_vector` takes them: the interior, the perimeter (none without that map) and the vector."""
        ...


@dataclass(frozen=True)
class VectorWatershed:
    """The vector watershed of the models this recipe trains: the interior and the vector, no perimeter map."""

    tunable: ClassVar[tuple[str, ...]] = TUNABLE_WITHOUT_BORDER
    flow: Settings = field(default=DEFAULT)

    def has_keep_rule(self) -> bool:
        return True

    def split(self, maps: NDArray[np.float32]) -> Split:
        return maps[0], None, maps[1:3]

    def instances(self, maps: NDArray[np.float32]) -> NDArray[np.int32]:
        return instance_map(*self.split(maps), self.flow)

    def at_size(self, size: int) -> Self:
        return type(self)(DEFAULT.scaled(size))

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(replace(self.flow, **{name: type(getattr(self.flow, name))(value) for name, value in settings.items()}))

    def thresholds(self) -> dict[str, float]:
        values = asdict(self.flow)
        return {name: values[name] for name in self.tunable}
