"""Partial stubs for rasterio.features: `rasterize` into an array, `shapes` of an array (the file-writing and masked cases are left out)."""

from collections.abc import Iterable, Iterator
from typing import Any, Literal, overload

import numpy as np
from affine import Affine
from numpy.typing import DTypeLike, NDArray
from shapely.geometry.base import BaseGeometry

@overload
def rasterize(
    shapes: Iterable[BaseGeometry | None],
    out_shape: tuple[int, int],
    transform: Affine = ...,
    *,
    dtype: Literal["uint8"],
) -> NDArray[np.uint8]: ...
@overload
def rasterize(
    shapes: Iterable[BaseGeometry | None],
    out_shape: tuple[int, int],
    transform: Affine = ...,
    *,
    dtype: DTypeLike | None = None,
) -> NDArray[Any]: ...
def shapes(
    source: NDArray[Any],
    mask: NDArray[np.bool_] | None = None,
    connectivity: Literal[4, 8] = 4,
    transform: Affine = ...,
) -> Iterator[tuple[dict[str, Any], float]]: ...
