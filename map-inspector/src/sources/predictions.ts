import { withTask } from "@/core/activity";
import { type ChannelName, type ChannelNames } from "@/core/manifest";
import { unpack } from "@/core/quant";
import { type ChannelTile } from "@/core/raster";
import { type VectorTile } from "@/core/raster";
import { type TileKey } from "@/core/tile";

import { type ByteSource } from "./bytes";
import { vectorize } from "./hf/dataset";
import { openParquet, type ParquetFile, readRows } from "./parquet";
import { type PredictionInfo, type PredictionProvider, type TileSource } from "./types";

export interface PredictionFileSpec {
  readonly id: string;
  readonly label: string;
  readonly channels: readonly ChannelName[];
  readonly channelNames?: ChannelNames;
  readonly source: ByteSource;
  readonly polygons?: ByteSource;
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

// one building a model found, as stored in a polygons file
interface Instance {
  readonly instance_id?: number;
  readonly geometry?: unknown;
}

// A tile's instance ids start again at 1 on every tile, so they are mixed with the tile's place to keep the colours of neighbouring tiles
// apart. A building cut by a tile border is two pieces with two ids, and so two colours; the outline is drawn from the real edges only
const INSTANCE_SPREAD = 1024;

export function instanceTile(instances: unknown, x: number, y: number): VectorTile {
  const stored = Array.isArray(instances) ? (instances as readonly Instance[]) : [];
  return vectorize(
    stored.flatMap((i) =>
      i.geometry instanceof Uint8Array
        ? [{ osmId: (x * 7 + y * 13) * INSTANCE_SPREAD + (i.instance_id ?? 0), geometry: i.geometry }]
        : [],
    ),
    x,
    y,
  );
}

// predictions from parquet files, wherever they live: one row per tile, one fixed-size-binary column per channel
export class ParquetPredictions implements PredictionProvider {
  private readonly indexes = new Map<string, Promise<FileIndex>>();

  constructor(private readonly specs: readonly PredictionFileSpec[]) {}

  list(): Promise<readonly PredictionInfo[]> {
    return Promise.resolve(
      this.specs.map(({ id, label, channels, channelNames, polygons }) => ({
        id,
        label,
        channels,
        ...(channelNames && { channelNames }),
        polygons: polygons !== undefined,
      })),
    );
  }

  channel(id: string, channel: ChannelName): TileSource<ChannelTile> {
    const spec = this.specs.find((s) => s.id === id);
    if (!spec) throw new Error(`unknown prediction set ${id}`);
    return {
      id: `${id}/${channel}`,
      label: `${spec.label} · ${channel}`,
      getTile: async (key) => {
        const { file, rows, size, levels } = await this.index(spec.id, spec.label, spec.source);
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

  // the buildings of a set as geometry, drawn by the map at any zoom; null for a set without a polygons file
  polygons(id: string): TileSource<VectorTile> | null {
    const spec = this.specs.find((s) => s.id === id);
    const source = spec?.polygons;
    if (!spec || !source) return null;
    return {
      id: `${id}/polygons`,
      label: `${spec.label} · polygons`,
      getTile: async (key) => {
        const { file, rows } = await this.index(`${id}/polygons`, `${spec.label} polygons`, source);
        const row = rows.get(`${key.projectId}/${tileId(key)}`);
        if (row === undefined) return null;
        const [r] = await readRows(file, ["instances"], row, row + 1, true);
        return instanceTile(r?.instances, key.x, key.y);
      },
    };
  }

  private index(id: string, label: string, source: ByteSource): Promise<FileIndex> {
    let p = this.indexes.get(id);
    if (!p) {
      p = withTask(`Loading ${label}`, null, async () => {
        const file = await openParquet(source);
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
      this.indexes.set(id, p);
    }
    return p;
  }
}
