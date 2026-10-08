import { type RgbaTile } from "./raster";
import { TILE_PX } from "./tile";

const RGBA = [96, 98, 106, 165] as const; // neutral grey, translucent enough that the map underneath still reads

// one shared tile for every missing one: it is never changed, and consumers can recognise it by identity to reuse what they made from it
export const OUTSIDE_TILE: RgbaTile = {
  kind: "rgba",
  size: TILE_PX,
  data: Uint8ClampedArray.from({ length: TILE_PX * TILE_PX * 4 }, (_, i) => RGBA[i % 4] ?? 0),
};
