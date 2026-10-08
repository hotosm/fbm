import { addProtocol } from "maplibre-gl";

import { type ChannelName } from "@/core/manifest";
import { MIN_ZOOM, TILE_PX, ZOOM } from "@/core/tile";
import { type TileSource } from "@/sources/types";

import { encodePng, renderTile } from "./render";

const SCHEME = "mosaic";

interface Registered {
  readonly source: TileSource;
  readonly channel?: ChannelName;
}

// layer id -> where its tiles come from; the map only ever sees mosaic://<layer id>/<project>/{z}/{x}/{y} URLs
const registry = new Map<string, Registered>();
let empty: Promise<ArrayBuffer> | undefined;

export function registerSource(layerId: string, source: TileSource, channel?: ChannelName): void {
  registry.set(layerId, channel ? { source, channel } : { source });
}

export const tileUrl = (layerId: string, projectId: number): string =>
  `${SCHEME}://${encodeURIComponent(layerId)}/${projectId}/{z}/{x}/{y}`;

// a tile at z < 19 is its 2^d x 2^d z19 descendants drawn into one 256 px tile; absent descendants stay transparent
async function composite(
  reg: Registered,
  projectId: number,
  z: number,
  x: number,
  y: number,
  signal: AbortSignal,
): Promise<Uint8ClampedArray | null> {
  const n = 2 ** (ZOOM - z);
  const cell = TILE_PX / n;
  const canvas = new OffscreenCanvas(TILE_PX, TILE_PX);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2d canvas unavailable");
  ctx.imageSmoothingQuality = "high";
  let any = false as boolean; // set from the concurrent callbacks below, which control-flow analysis cannot see
  await Promise.all(
    Array.from({ length: n * n }, async (_, i) => {
      const dx = i % n;
      const dy = Math.floor(i / n);
      const tile = await reg.source.getTile({ projectId, x: x * n + dx, y: y * n + dy }, signal);
      if (!tile || signal.aborted) return;
      const bitmap = await createImageBitmap(
        new ImageData(new Uint8ClampedArray(renderTile(tile, reg.channel)), TILE_PX, TILE_PX),
      );
      ctx.drawImage(bitmap, dx * cell, dy * cell, cell, cell);
      bitmap.close();
      any = true;
    }),
  );
  return any ? ctx.getImageData(0, 0, TILE_PX, TILE_PX).data : null;
}

export function installTileProtocol(): void {
  addProtocol(SCHEME, async (params, abort) => {
    const [layer, project, z, x, y] = params.url.slice(SCHEME.length + 3).split("/") as [
      string,
      string,
      string,
      string,
      string,
    ];
    const reg = registry.get(decodeURIComponent(layer));
    // an empty PNG rather than an error keeps MapLibre quiet for tiles the source simply does not have
    empty ??= encodePng(new Uint8ClampedArray(4), 1);
    const level = Number(z);
    if (!reg || level > ZOOM || level < MIN_ZOOM) return { data: (await empty).slice(0) };
    const pid = Number(project);
    const rgba =
      level === ZOOM
        ? await reg.source
            .getTile({ projectId: pid, x: Number(x), y: Number(y) }, abort.signal)
            .then((t) => (t ? renderTile(t, reg.channel) : null))
        : await composite(reg, pid, level, Number(x), Number(y), abort.signal);
    return { data: rgba ? await encodePng(rgba) : (await empty).slice(0) };
  });
}
