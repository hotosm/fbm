"""The watershed as the training's sweeps see it: something that finds the buildings in a tile's maps with settings, and says which settings are worth moving.

`predictions.watersheds` has one class for each kind of decoder and fits this protocol; the worker does not import it (it is the pod's own package), and trains the vector one,
`VectorWatershed`, so the validation of a run and the sweep after it need nothing else.
"""

from dataclasses import asdict, dataclass, field, replace
from typing import ClassVar, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from postprocess_vector import DEFAULT, TUNABLE, Settings, instance_map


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


@dataclass(frozen=True)
class VectorWatershed:
    """The vector watershed of the models this recipe trains."""

    tunable: ClassVar[tuple[str, ...]] = TUNABLE
    flow: Settings = field(default=DEFAULT)

    def has_keep_rule(self) -> bool:
        return True

    def instances(self, maps: NDArray[np.float32]) -> NDArray[np.int32]:
        return instance_map(maps[0], maps[1], maps[2:4], self.flow)

    def at_size(self, size: int) -> Self:
        return type(self)(DEFAULT.scaled(size))

    def with_settings(self, settings: dict[str, float]) -> Self:
        return type(self)(replace(self.flow, **{name: type(getattr(self.flow, name))(value) for name, value in settings.items()}))

    def thresholds(self) -> dict[str, float]:
        values = asdict(self.flow)
        return {name: values[name] for name in self.tunable}
