import { type ChannelName } from "@/core/manifest";
import { type ChannelTile, type LabelTile, type Tile } from "@/core/raster";
import { TILE_PX } from "@/core/tile";

// colour per channel; alpha rises with probability so background stays see-through
const CHANNEL_RGB: Record<ChannelName, readonly [number, number, number]> = {
  mask: [255, 64, 96],
  boundary: [255, 214, 10],
  contact: [64, 220, 255],
};

// golden-angle hues keep neighbouring OSM ids visually distinct without graph colouring
function buildingRgb(osmId: number): [number, number, number] {
  const h = ((osmId * 137.508) % 360) / 60;
  const f = h - Math.floor(h);
  const [p, q, t] = [0.35, 1 - 0.65 * f, 0.35 + 0.65 * f];
  return (
    [
      [1, t, p],
      [q, 1, p],
      [p, 1, t],
      [p, q, 1],
      [t, p, 1],
      [1, p, q],
    ][Math.floor(h) % 6] as [number, number, number]
  ).map((v) => Math.round(v * 255)) as [number, number, number];
}

function renderLabels(tile: LabelTile): Uint8ClampedArray {
  const out = new Uint8ClampedArray(TILE_PX * TILE_PX * 4);
  const { data, size } = tile;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const v = data[y * size + x] ?? 0;
      if (!v) continue;
      const [r, g, b] = buildingRgb(tile.buildings[v - 1]?.osmId ?? 0);
      // a 1 px edge where a neighbour belongs to another building (or none), in a darker shade of the fill. Both are opaque: how
      // see-through the buildings are is the layer opacity's job alone, so at its maximum they cover what is underneath
      const edge =
        x === 0 ||
        y === 0 ||
        x === size - 1 ||
        y === size - 1 ||
        data[y * size + x - 1] !== v ||
        data[y * size + x + 1] !== v ||
        data[(y - 1) * size + x] !== v ||
        data[(y + 1) * size + x] !== v;
      out.set(edge ? [r * 0.55, g * 0.55, b * 0.55, 255] : [r, g, b, 255], (y * size + x) * 4);
    }
  }
  return out;
}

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

export function renderTile(tile: Tile, channel?: ChannelName): Uint8ClampedArray {
  if (tile.kind === "rgba") return tile.data;
  if (tile.kind === "label") return renderLabels(tile);
  return renderChannel(tile, channel ?? "mask");
}

export async function encodePng(rgba: Uint8ClampedArray, size = TILE_PX): Promise<ArrayBuffer> {
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("2d canvas unavailable");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), size, size), 0, 0);
  return (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer();
}
