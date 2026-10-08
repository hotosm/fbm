import { withTask } from "@/core/activity";
import { type ChannelName } from "@/core/manifest";
import { unpack } from "@/core/quant";
import { type ChannelTile } from "@/core/raster";
import { type TileKey } from "@/core/tile";

import { type ByteSource } from "./bytes";
import { openParquet, type ParquetFile, readRows } from "./parquet";
import { type PredictionInfo, type PredictionProvider, type TileSource } from "./types";

export interface PredictionFileSpec {
  readonly id: string;
  readonly label: string;
  readonly channels: readonly ChannelName[];
  readonly source: ByteSource;
}

// HF files follow the README (256 px, 32 levels); older local files say otherwise in their schema metadata
const DEFAULT_SIZE = 256;
const DEFAULT_LEVELS = 32;

const tileId = (k: TileKey): string => `OAM-${k.x}-${k.y}-19`;

interface FileIndex {
  readonly file: ParquetFile;
  readonly rows: Map<string, number>;
  readonly size: number;
  readonly levels: number;
}

// predictions from parquet files, wherever they live: one row per tile, one fixed-size-binary column per channel
export class ParquetPredictions implements PredictionProvider {
  private readonly indexes = new Map<string, Promise<FileIndex>>();

  constructor(private readonly specs: readonly PredictionFileSpec[]) {}

  list(): Promise<readonly PredictionInfo[]> {
    return Promise.resolve(this.specs.map(({ id, label, channels }) => ({ id, label, channels })));
  }

  channel(id: string, channel: ChannelName): TileSource<ChannelTile> {
    const spec = this.specs.find((s) => s.id === id);
    if (!spec) throw new Error(`unknown prediction set ${id}`);
    return {
      id: `${id}/${channel}`,
      label: `${spec.label} · ${channel}`,
      getTile: async (key) => {
        const { file, rows, size, levels } = await this.index(spec);
        const row = rows.get(`${key.projectId}/${tileId(key)}`);
        if (row === undefined) return null;
        const [r] = await readRows(file, [channel], row, row + 1, true);
        const bytes = r?.[channel];
        return bytes instanceof Uint8Array
          ? { kind: "channel", size, levels, data: unpack(bytes, levels, size) }
          : null;
      },
    };
  }

  private index(spec: PredictionFileSpec): Promise<FileIndex> {
    let p = this.indexes.get(spec.id);
    if (!p) {
      p = withTask(`Loading ${spec.label}`, null, async () => {
        const file = await openParquet(spec.source);
        const rows = new Map<string, number>();
        const ids = await readRows(file, ["project_id", "tile_id"], 0, file.numRows);
        ids.forEach((r, i) => rows.set(`${String(r.project_id)}/${String(r.tile_id)}`, i));
        return {
          file,
          rows,
          size: Number(file.kv.size ?? DEFAULT_SIZE),
          levels: Number(file.kv.levels ?? DEFAULT_LEVELS),
        };
      });
      this.indexes.set(spec.id, p);
    }
    return p;
  }
}
