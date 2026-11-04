import { addProtocol } from "maplibre-gl";

import { actionIsRecent, reportError, startTask, type Tracker } from "@/core/activity";
import { diffTiles } from "@/core/diff";
import { type ChannelName } from "@/core/manifest";
import { OUTSIDE_SOLID_TILE, OUTSIDE_TILE } from "@/core/outside";
import { type RgbaTile } from "@/core/raster";
import { MAX_VECTOR_ZOOM, MIN_ZOOM, TILE_PX, type TileKey, ZOOM } from "@/core/tile";
import { type TileSource } from "@/sources/types";

import { encodePng, renderTile } from "./render";
import { CORNERS_MIN_ZOOM, drawBuildings, drawCorners } from "./vector";

const SCHEME = "mosaic";

interface Registered {
  readonly source: TileSource;
  readonly channel?: ChannelName;
  // geometry, drawn by the protocol at whatever zoom is asked for instead of being a raster that only exists at z19
  readonly vector?: boolean;
  // only the vertices of that geometry, a dot on each
  readonly corners?: boolean;
}

// layer id -> where its tiles come from; the map only ever sees mosaic://<layer id>/<project>/{z}/{x}/{y} URLs
const registry = new Map<string, Registered>();
let empty: Promise<ArrayBuffer> | undefined;

export function registerSource(
  layerId: string,
  source: TileSource,
  options: { channel?: ChannelName; vector?: boolean; corners?: boolean } = {},
): void {
  registry.set(layerId, { source, ...options });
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

// the source a registered layer draws from, for what has to read its geometry (picking a label under a click)
export const registeredSource = (layerId: string): TileSource | undefined => resolve(layerId)?.source;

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

// the z19 tiles of the project that lie under tile (z, x, y): one for z >= 19, 4^(19 - z) for a coarser zoom
function z19Keys(projectId: number, z: number, x: number, y: number): TileKey[] {
  if (z >= ZOOM) {
    const d = 2 ** (z - ZOOM);
    return [{ projectId, x: Math.floor(x / d), y: Math.floor(y / d) }];
  }
  const n = 2 ** (ZOOM - z);
  return Array.from({ length: n * n }, (_, i) => ({ projectId, x: x * n + (i % n), y: y * n + Math.floor(i / n) }));
}

// geometry is drawn at twice the tile's size, so its edges stay sharp on a high-density screen; MapLibre shows the 512 px image in the
// tile's 256 px
const VECTOR_RES = 2;

// ground-truth geometry drawn straight onto the tile asked for; null when the project has nothing there
async function drawVector(
  reg: Registered,
  projectId: number,
  z: number,
  x: number,
  y: number,
  signal: AbortSignal,
): Promise<Uint8ClampedArray | null> {
  if (reg.corners && z < CORNERS_MIN_ZOOM) return null;
  const found = await Promise.all(z19Keys(projectId, z, x, y).map((key) => reg.source.getTile(key, signal)));
  const tiles = found.filter((t) => t?.kind === "vector");
  if (tiles.length === 0 || signal.aborted) return null;
  const size = TILE_PX * VECTOR_RES;
  const ctx = new OffscreenCanvas(size, size).getContext("2d");
  if (!ctx) throw new Error("2d canvas unavailable");
  ctx.scale(VECTOR_RES, VECTOR_RES);
  (reg.corners ? drawCorners : drawBuildings)(ctx, tiles, z, x, y);
  return ctx.getImageData(0, 0, size, size).data;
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

// everything the map is waiting for at once counts as one task whose total grows as requests arrive, so its progress is how much of
// what has been asked for has come back. It stays open for a moment after the last request returns: the map often follows one wave of
// requests with the next straight away (the layers of a model that just loaded), and that is one wait, not two
const LINGER_MS = 600;
let batch: Tracker | null = null;
let outstanding = 0;
let closing: ReturnType<typeof setTimeout> | undefined;

async function counted<T>(work: () => Promise<T>): Promise<T> {
  clearTimeout(closing);
  batch ??= startTask("Loading map data");
  if (actionIsRecent()) batch.drive();
  batch.grow();
  outstanding++;
  const mine = batch;
  try {
    return await work();
  } catch (e) {
    reportError(e instanceof Error ? e.message : String(e));
    throw e;
  } finally {
    mine.tick();
    if (--outstanding === 0) {
      closing = setTimeout(() => {
        mine.end();
        batch = null;
      }, LINGER_MS);
    }
  }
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
    if (!reg || level > (reg.vector ? MAX_VECTOR_ZOOM : ZOOM) || level < MIN_ZOOM)
      return { data: (await empty).slice(0) };
    const pid = Number(project);
    const vector = reg.vector === true;
    const rgba = await counted(() =>
      vector
        ? drawVector(reg, pid, level, Number(x), Number(y), abort.signal)
        : level === ZOOM
          ? reg.source
              .getTile({ projectId: pid, x: Number(x), y: Number(y) }, abort.signal)
              .then((t) => (t ? renderTile(t, reg.channel) : null))
          : composite(reg, pid, level, Number(x), Number(y), abort.signal),
    );
    return { data: rgba ? await encodePng(rgba, vector ? TILE_PX * VECTOR_RES : TILE_PX) : (await empty).slice(0) };
  });
}
