import { type AsyncBuffer, type FileMetaData, parquetMetadataAsync, parquetReadObjects } from "hyparquet";

import { type ByteSource, openBytes, sourceKey } from "./bytes";

export interface ParquetFile {
  readonly buffer: AsyncBuffer;
  readonly metadata: FileMetaData;
  readonly numRows: number;
  // the file's key/value schema metadata, e.g. a prediction file's `size` and `levels`
  readonly kv: Readonly<Record<string, string>>;
}

// opened files are kept for the page's lifetime; the promise is stored so concurrent tile requests share one footer fetch
const opened = new Map<string, Promise<ParquetFile>>();

export function openParquet(source: ByteSource): Promise<ParquetFile> {
  const key = sourceKey(source);
  let p = opened.get(key);
  if (!p) {
    p = (async () => {
      const buffer = await openBytes(source);
      const metadata = await parquetMetadataAsync(buffer);
      const kv = Object.fromEntries((metadata.key_value_metadata ?? []).map((e) => [e.key, e.value ?? ""]));
      return { buffer, metadata, numRows: Number(metadata.num_rows), kv };
    })();
    opened.set(key, p);
    p.catch(() => opened.delete(key));
  }
  return p;
}

// useOffsetIndex fetches only the pages holding the requested rows, which turns a 20 MB image column chunk into about 0.5 MB.
// `binary` keeps un-annotated byte arrays as Uint8Array; hyparquet would otherwise decode them as (corrupting) utf8 strings
export function readRows(
  file: ParquetFile,
  columns: readonly string[],
  rowStart: number,
  rowEnd: number,
  binary = false,
): Promise<Record<string, unknown>[]> {
  return parquetReadObjects({
    file: file.buffer,
    metadata: file.metadata,
    columns: [...columns],
    rowStart,
    rowEnd,
    useOffsetIndex: true,
    utf8: !binary,
  });
}
