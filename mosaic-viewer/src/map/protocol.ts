import { addProtocol } from "maplibre-gl";

import { diffTiles } from "@/core/diff";
import { type ChannelName } from "@/core/manifest";
import { OUTSIDE_SOLID_TILE, OUTSIDE_TILE } from "@/core/outside";
import { type RgbaTile } from "@/core/raster";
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

// a `diff:<key a>|<key b>` layer is made on request from two registered ones, so it needs no registration of its own
function resolve(layerId: string): Registered | undefined {
  const direct = registry.get(layerId);
  if (direct || !layerId.startsWith("diff:")) return direct;
  const [ka, kb] = layerId.slice("diff:".length).split("|");
  const a = ka === undefined ? undefined : registry.get(ka);
  const b = kb === undefined ? undefined : registry.get(kb);
  if (!a || !b) return undefined;
  return {
    source: {
      id: layerId,
      label: layerId,
      getTile: async (key, signal) => {
        const [ta, tb] = await Promise.all([a.source.getTile(key, signal), b.source.getTile(key, signal)]);
        return diffTiles(ta, tb);
      },
    },
  };
}

export const tileUrl = (layerId: string, projectId: number): string =>
  `${SCHEME}://${encodeURIComponent(layerId)}/${projectId}/{z}/{x}/{y}`;

// the veil's two tiles are the same for every missing tile, so each is turned into a bitmap once and kept
const shared = new Map<RgbaTile, Promise<ImageBitmap>>();
function sharedBitmap(tile: RgbaTile): Promise<ImageBitmap> | undefined {
  if (tile !== OUTSIDE_TILE && tile !== OUTSIDE_SOLID_TILE) return undefined;
  let bitmap = shared.get(tile);
  if (!bitmap) {
    bitmap = createImageBitmap(new ImageData(new Uint8ClampedArray(tile.data), TILE_PX, TILE_PX));
    shared.set(tile, bitmap);
  }
  return bitmap;
}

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
      // up to 4^d cells can be missing tiles, all identical
      const kept = tile.kind === "rgba" ? sharedBitmap(tile) : undefined;
      const bitmap =
        (await kept) ??
        (await createImageBitmap(
          new ImageData(new Uint8ClampedArray(renderTile(tile, reg.channel)), TILE_PX, TILE_PX),
        ));
      ctx.drawImage(bitmap, dx * cell, dy * cell, cell, cell);
      if (!kept) bitmap.close();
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
    const reg = resolve(decodeURIComponent(layer));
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
