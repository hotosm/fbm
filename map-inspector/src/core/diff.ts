import { type RgbaTile, type Tile, type VectorTile } from "./raster";
import { fillPolygon } from "./rasterize";
import { TILE_PX } from "./tile";

// agreement colours: building on both sides, or on one side only
export const DIFF_RGB = {
  both: [74, 222, 128],
  onlyA: [255, 140, 0],
  onlyB: [0, 170, 255],
} as const;

// where the polygons of a ground-truth tile cover, sampled at pixel centres like the dataset's own masks
function covered(tile: VectorTile): Uint8Array {
  const cover = new Uint16Array(TILE_PX * TILE_PX);
  for (const b of tile.buildings) fillPolygon(b.rings, TILE_PX, 1, cover);
  return Uint8Array.from(cover, (v) => (v > 0 ? 1 : 0));
}

// 1 where a tile says "building" at each of its 256 x 256 display pixels: ground truth covering it, or a channel at or above half its
// range. Channels of any resolution are sampled nearest-neighbour, so 128 px and 256 px predictions can be compared directly
export function foreground(tile: Tile | null): Uint8Array {
  if (tile?.kind === "vector") return covered(tile);
  const out = new Uint8Array(TILE_PX * TILE_PX);
  if (!tile || tile.kind === "rgba") return out;
  const { size, data, levels } = tile;
  const half = (levels - 1) / 2;
  for (let y = 0; y < TILE_PX; y++) {
    const row = Math.floor((y * size) / TILE_PX) * size;
    for (let x = 0; x < TILE_PX; x++) {
      out[y * TILE_PX + x] = (data[row + Math.floor((x * size) / TILE_PX)] ?? 0) >= half ? 1 : 0;
    }
  }
  return out;
}

// the pixels where two tiles agree and where only one marks a building; null when neither side has the tile at all
export function diffTiles(a: Tile | null, b: Tile | null): RgbaTile | null {
  if (!a && !b) return null;
  const fa = foreground(a);
  const fb = foreground(b);
  const data = new Uint8ClampedArray(TILE_PX * TILE_PX * 4);
  for (let i = 0; i < fa.length; i++) {
    const inA = fa[i] === 1;
    const inB = fb[i] === 1;
    if (!inA && !inB) continue;
    const [r, g, bl] = inA && inB ? DIFF_RGB.both : inA ? DIFF_RGB.onlyA : DIFF_RGB.onlyB;
    data.set([r, g, bl, inA && inB ? 150 : 210], i * 4);
  }
  return { kind: "rgba", size: TILE_PX, data };
}
