"""The compute functions the repo calls; pyarrow.compute generates them at run time."""

from typing import Any, overload

from pyarrow import Array, ChunkedArray, DataType, Scalar

@overload
def split_pattern(
    strings: Array[str],
    /,
    pattern: str,
    *,
    max_splits: int | None = None,
    reverse: bool = False,
    options: object = None,
    memory_pool: object = None,
) -> Array[list[str]]: ...
@overload
def split_pattern(
    strings: ChunkedArray[str],
    /,
    pattern: str,
    *,
    max_splits: int | None = None,
    reverse: bool = False,
    options: object = None,
    memory_pool: object = None,
) -> ChunkedArray[list[str]]: ...
@overload
def split_pattern(
    strings: ChunkedArray[Any],
    /,
    pattern: str,
    *,
    max_splits: int | None = None,
    reverse: bool = False,
    options: object = None,
    memory_pool: object = None,
) -> ChunkedArray[list[str]]: ...
@overload
def list_element(lists: Array[Any], index: int, /, *, memory_pool: object = None) -> Array[Any]: ...
@overload
def list_element(lists: ChunkedArray[Any], index: int, /, *, memory_pool: object = None) -> ChunkedArray[Any]: ...
@overload
def cast(
    arr: Array[Any], target_type: DataType | None = None, safe: bool | None = None, options: object = None, memory_pool: object = None
) -> Array[Any]: ...
@overload
def cast(
    arr: ChunkedArray[Any],
    target_type: DataType | None = None,
    safe: bool | None = None,
    options: object = None,
    memory_pool: object = None,
) -> ChunkedArray[Any]: ...
@overload
def struct_field(
    values: Array[Any], /, indices: str | int | list[str | int], *, options: object = None, memory_pool: object = None
) -> Array[Any]: ...
@overload
def struct_field(
    values: ChunkedArray[Any], /, indices: str | int | list[str | int], *, options: object = None, memory_pool: object = None
) -> ChunkedArray[Any]: ...
@overload
def list_flatten(lists: Array[Any], /, recursive: bool = False, *, options: object = None, memory_pool: object = None) -> Array[Any]: ...
@overload
def list_flatten(
    lists: ChunkedArray[Any], /, recursive: bool = False, *, options: object = None, memory_pool: object = None
) -> ChunkedArray[Any]: ...
def max(
    array: Array[Any] | ChunkedArray[Any],
    /,
    *,
    skip_nulls: bool = True,
    min_count: int = 1,
    options: object = None,
    memory_pool: object = None,
) -> Scalar[Any]: ...
