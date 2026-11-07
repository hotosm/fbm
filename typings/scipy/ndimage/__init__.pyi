"""Partial stubs for scipy.ndimage: the functions this repo calls, without their `output=` / `distances=` / `indices=` buffers."""

from collections.abc import Sequence
from typing import Literal, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

_T = TypeVar("_T", bound=np.generic)

def label(input: ArrayLike, structure: ArrayLike | None = None) -> tuple[NDArray[np.int32], int]: ...
def find_objects(input: NDArray[np.integer], max_label: int = 0) -> list[tuple[slice, ...] | None]: ...  # noqa: A002
def gaussian_filter(  # the output has the dtype of the input
    input: NDArray[_T],  # noqa: A002
    sigma: float | Sequence[float],
    order: int = 0,
    mode: Literal["reflect", "constant", "nearest", "mirror", "wrap"] = "reflect",
    cval: float = 0.0,
    truncate: float = 4.0,
    *,
    radius: int | Sequence[int] | None = None,
    axes: Sequence[int] | None = None,
) -> NDArray[_T]: ...
def map_coordinates(  # the output has the dtype of the input
    input: NDArray[_T],  # noqa: A002
    coordinates: ArrayLike,
    order: int = 3,
    mode: Literal["reflect", "grid-mirror", "constant", "grid-constant", "nearest", "mirror", "grid-wrap", "wrap"] = "constant",
    cval: float = 0.0,
    prefilter: bool = True,
) -> NDArray[_T]: ...
@overload
def distance_transform_edt(input: ArrayLike, sampling: float | Sequence[float] | None = None) -> NDArray[np.float64]: ...  # noqa: A002
@overload
def distance_transform_edt(  # the indices of the nearest zero of the input, (ndim, ...)
    input: ArrayLike,  # noqa: A002
    sampling: float | Sequence[float] | None = None,
    *,
    return_distances: Literal[False],
    return_indices: Literal[True],
) -> NDArray[np.int32]: ...
