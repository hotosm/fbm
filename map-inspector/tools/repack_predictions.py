# pyright: reportAttributeAccessIssue=false, reportArgumentType=false
# (the pyarrow stubs lack compute functions and list dictionaries)
# rewrites a packed-channels parquet so a browser can read single tiles from it with range requests
# usage: uv run --with pyarrow python tools/repack_predictions.py <in.parquet> <out.parquet>
# the viewer fetches one tile's cell per channel, which is cheap only if the file has (1) rows sorted so a project's tiles sit together,
# (2) small row groups, so no read has to decode far more than it needs, and (3) a page index, so a read can skip to the one data page
# holding its row. A single 72k-row group without one costs a 589 MB decode per tile
import sys
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROWS_PER_GROUP = 1000
PAGE_BYTES = 256 * 1024  # about 32 rows of an 8 KB cell, so a read pulls tens of KB rather than a megabyte

src, dst = sys.argv[1:3]
t = pq.read_table(src)
parts = pc.split_pattern(t["tile_id"], "-")  # OAM-<x>-<y>-<z>
x = pc.cast(pc.list_element(parts, 1), pa.int64())
y = pc.cast(pc.list_element(parts, 2), pa.int64())
t = t.append_column("_x", x).append_column("_y", y).sort_by([("project_id", "ascending"), ("_x", "ascending"), ("_y", "ascending")]).drop(["_x", "_y"])
binary = [f.name for f in t.schema if pa.types.is_fixed_size_binary(f.type)]
pq.write_table(
    t, dst, row_group_size=ROWS_PER_GROUP, compression="snappy", write_page_index=True,
    data_page_size=PAGE_BYTES, write_batch_size=16,
    use_dictionary=[c for c in t.column_names if c not in binary],  # packed probabilities do not repeat, so a dictionary only costs
)
f = pq.ParquetFile(dst)
print(f"{dst}: {f.metadata.num_rows} rows, {f.metadata.num_row_groups} row groups, channels {binary}")
