import { type RgbaTile } from "./raster";
import { TILE_PX } from "./tile";

const PERIOD = 16; // px; divides the tile size, so the stripes carry on unbroken from tile to tile

function make(opaque: (x: number, y: number) => boolean): RgbaTile {
  const data = new Uint8ClampedArray(TILE_PX * TILE_PX * 4);
  for (let y = 0; y < TILE_PX; y++) {
    for (let x = 0; x < TILE_PX; x++) if (opaque(x, y)) data[(y * TILE_PX + x) * 4 + 3] = 255;
  }
  return { kind: "rgba", size: TILE_PX, data };
}

// the veil over tiles the dataset does not have is two tiles drawn as two layers: black diagonal stripes, and underneath them a solid
// black one that the layer only shows near its slider's maximum, where the stripes close up into a completely black fill.
// Each is one shared tile for every missing one: never changed, and consumers recognise it by identity to reuse what they made from it
export const OUTSIDE_TILE: RgbaTile = make((x, y) => (x + y) % PERIOD < PERIOD / 2);
export const OUTSIDE_SOLID_TILE: RgbaTile = make(() => true);
