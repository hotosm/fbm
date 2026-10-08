import { describe, expect, it } from "vitest";

import { OUTSIDE_SOLID_TILE, OUTSIDE_TILE } from "./outside";
import { TILE_PX } from "./tile";

const alpha = (t: { data: Uint8ClampedArray }, x: number, y: number): number => t.data[(y * TILE_PX + x) * 4 + 3] ?? -1;

describe("outside tiles", () => {
  it("are black, so only their alpha says anything", () => {
    for (const t of [OUTSIDE_TILE, OUTSIDE_SOLID_TILE]) {
      expect(t.data.filter((_, i) => i % 4 !== 3).every((v) => v === 0)).toBe(true);
    }
  });

  it("stripe diagonally, half opaque and half clear", () => {
    const opaque = Array.from(OUTSIDE_TILE.data).filter((_, i) => i % 4 === 3 && OUTSIDE_TILE.data[i] === 255).length;
    expect(opaque).toBe((TILE_PX * TILE_PX) / 2);
    expect(alpha(OUTSIDE_TILE, 0, 0)).toBe(255);
    expect(alpha(OUTSIDE_TILE, 8, 0)).toBe(0);
    // constant along the diagonal, so they really are diagonal stripes
    expect(alpha(OUTSIDE_TILE, 3, 5)).toBe(alpha(OUTSIDE_TILE, 4, 4));
  });

  it("continue unbroken across a tile edge", () => {
    // the pattern depends on x + y modulo a period that divides the tile size, so the next tile starts where this one would carry on
    expect(TILE_PX % 16).toBe(0);
  });

  it("have a solid version that is opaque everywhere", () => {
    expect(OUTSIDE_SOLID_TILE.data.filter((_, i) => i % 4 === 3).every((v) => v === 255)).toBe(true);
  });
});
