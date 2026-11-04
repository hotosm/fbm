import { describe, expect, it } from "vitest";

import { idsAt, ringsContain } from "./pick";
import { type VectorTile } from "./raster";

const square = (x0: number, y0: number, x1: number, y1: number): [number, number][] => [
  [x0, y0],
  [x1, y0],
  [x1, y1],
  [x0, y1],
];

describe("ringsContain", () => {
  it("is true inside a ring and false outside it", () => {
    expect(ringsContain([square(10, 10, 50, 50)], 30, 30)).toBe(true);
    expect(ringsContain([square(10, 10, 50, 50)], 60, 30)).toBe(false);
  });

  it("treats a ring inside another as a hole", () => {
    const rings = [square(10, 10, 90, 90), square(40, 40, 60, 60)];
    expect(ringsContain(rings, 20, 20)).toBe(true);
    expect(ringsContain(rings, 50, 50)).toBe(false);
  });
});

describe("idsAt", () => {
  it("names the buildings under the point", () => {
    const tile: VectorTile = {
      kind: "vector",
      x: 1,
      y: 2,
      buildings: [
        { osmId: 7, rings: [square(0, 0, 20, 20)], edges: [] },
        { osmId: 8, rings: [square(100, 100, 120, 120)], edges: [] },
      ],
    };
    expect(idsAt(tile, 10, 10)).toEqual([7]);
    expect(idsAt(tile, 50, 50)).toEqual([]);
  });
});
