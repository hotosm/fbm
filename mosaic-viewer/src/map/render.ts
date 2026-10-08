import { type ChannelName } from "@/core/manifest";
import { type ChannelTile, type Tile, type VectorTile } from "@/core/raster";
import { TILE_PX, ZOOM } from "@/core/tile";

import { drawBuildings } from "./vector";

// colour per channel; alpha rises with probability so background stays see-through
const CHANNEL_RGB: Record<ChannelName, readonly [number, number, number]> = {
  mask: [255, 64, 96],
  boundary: [255, 214, 10],
  contact: [64, 220, 255],
};

// bilinear sample of a size x size grid at tile pixel (px, py), so 128 px predictions are smooth at 256 px
function renderChannel(tile: ChannelTile, channel: ChannelName): Uint8ClampedArray {
  const out = new Uint8ClampedArray(TILE_PX * TILE_PX * 4);
  const { data, size, levels } = tile;
  const scale = size / TILE_PX;
  const max = levels - 1;
  const [r, g, b] = CHANNEL_RGB[channel];
  for (let y = 0; y < TILE_PX; y++) {
    const fy = Math.min(size - 1, Math.max(0, (y + 0.5) * scale - 0.5));
    const y0 = Math.floor(fy),
      y1 = Math.min(size - 1, y0 + 1),
      ty = fy - y0;
    for (let x = 0; x < TILE_PX; x++) {
      const fx = Math.min(size - 1, Math.max(0, (x + 0.5) * scale - 0.5));
      const x0 = Math.floor(fx),
        x1 = Math.min(size - 1, x0 + 1),
        tx = fx - x0;
      const top = (data[y0 * size + x0] ?? 0) * (1 - tx) + (data[y0 * size + x1] ?? 0) * tx;
      const bot = (data[y1 * size + x0] ?? 0) * (1 - tx) + (data[y1 * size + x1] ?? 0) * tx;
      const p = (top * (1 - ty) + bot * ty) / max;
      out.set([r, g, b, Math.round(p * 220)], (y * TILE_PX + x) * 4);
    }
  }
  return out;
}

// a ground-truth tile at its own zoom; the map draws these itself at the zoom it needs (see protocol.ts), so this is for completeness
function renderVector(tile: VectorTile): Uint8ClampedArray {
  const ctx = new OffscreenCanvas(TILE_PX, TILE_PX).getContext("2d");
  if (!ctx) throw new Error("2d canvas unavailable");
  drawBuildings(ctx, [tile], ZOOM, tile.x, tile.y);
  return ctx.getImageData(0, 0, TILE_PX, TILE_PX).data;
}

export function renderTile(tile: Tile, channel?: ChannelName): Uint8ClampedArray {
  if (tile.kind === "rgba") return tile.data;
  if (tile.kind === "vector") return renderVector(tile);
  return renderChannel(tile, channel ?? "mask");
}

export async function encodePng(rgba: Uint8ClampedArray, size = TILE_PX): Promise<ArrayBuffer> {
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2d canvas unavailable");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), size, size), 0, 0);
  return (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer();
}
