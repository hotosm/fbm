"""Partial stubs for rasterio: the part this repo uses (`open` of a local file for reading, `Affine`)."""

import os
from collections.abc import Sequence
from typing import Any, Literal, Self

from affine import Affine as Affine
from numpy.typing import NDArray
from rasterio.crs import CRS

class DatasetReader:
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...
    @property
    def crs(self) -> CRS | None: ...
    @property
    def count(self) -> int: ...
    @property
    def dtypes(self) -> tuple[str, ...]: ...
    @property
    def transform(self) -> Affine: ...
    def read(self, indexes: Sequence[int]) -> NDArray[Any]: ...  # the dtype is the file's: the caller says what it expects

def open(fp: str | os.PathLike[str], mode: Literal["r"] = "r") -> DatasetReader: ...
