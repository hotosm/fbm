"""The parquet readers and writers the repo uses."""

from collections.abc import Sequence
from os import PathLike
from types import TracebackType
from typing import Any, Self

from pyarrow import Schema, Table

type Source = str | PathLike[str]

class ColumnChunkMetaData:
    @property
    def path_in_schema(self) -> str: ...
    @property
    def has_offset_index(self) -> bool: ...

class RowGroupMetaData:
    @property
    def num_rows(self) -> int: ...
    def column(self, i: int) -> ColumnChunkMetaData: ...

class FileMetaData:
    @property
    def num_rows(self) -> int: ...
    @property
    def num_row_groups(self) -> int: ...
    @property
    def num_columns(self) -> int: ...
    def row_group(self, i: int) -> RowGroupMetaData: ...

class ParquetFile:
    def __init__(
        self,
        source: Source,
        *,
        metadata: FileMetaData | None = None,
        memory_map: bool = False,
        buffer_size: int = 0,
        pre_buffer: bool = True,
    ) -> None: ...
    @property
    def metadata(self) -> FileMetaData: ...
    @property
    def num_row_groups(self) -> int: ...
    @property
    def schema_arrow(self) -> Schema: ...
    def read(self, columns: Sequence[str] | None = None, use_threads: bool = True, use_pandas_metadata: bool = False) -> Table: ...
    def read_row_group(
        self, i: int, columns: Sequence[str] | None = None, use_threads: bool = True, use_pandas_metadata: bool = False
    ) -> Table: ...

class ParquetWriter:
    def __init__(
        self,
        where: Source,
        schema: Schema,
        *,
        use_dictionary: bool | Sequence[str] = True,
        compression: str = "snappy",
        write_batch_size: int | None = None,
        write_page_index: bool = False,
        data_page_size: int | None = None,
    ) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None: ...
    def write_table(self, table: Table, row_group_size: int | None = None) -> None: ...
    def close(self) -> None: ...

def read_table(
    source: Source,
    *,
    columns: Sequence[str] | None = None,
    use_threads: bool = True,
    schema: Schema | None = None,
    memory_map: bool = False,
    filters: Any = None,
) -> Table: ...
def read_schema(where: Source, memory_map: bool = False) -> Schema: ...
def read_metadata(where: Source, memory_map: bool = False) -> FileMetaData: ...
def write_table(
    table: Table,
    where: Source,
    row_group_size: int | None = None,
    *,
    use_dictionary: bool | Sequence[str] = True,
    compression: str = "snappy",
    data_page_size: int | None = None,
    write_batch_size: int | None = None,
    write_page_index: bool = False,
) -> None: ...
