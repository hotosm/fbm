import { describe, expect, it } from "vitest";

import { lat, lon } from "@/core/tile";

import { instanceTile } from "./predictions";

const u32 = (n: number): number[] => [...new Uint8Array(new Uint32Array([n]).buffer)];
const f64 = (n: number): number[] => [...new Uint8Array(new Float64Array([n]).buffer)];
// a little-endian polygon with one ring, as the polygons files store them, from tile pixel coordinates
function square(x: number, y: number, [x0, y0, x1, y1]: [number, number, number, number]): Uint8Array {
  const corners = [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
    [x0, y0],
  ] as const;
  const bytes = [1, 3, 0, 0, 0, ...u32(1), ...u32(corners.length)];
  for (const [px, py] of corners) bytes.push(...f64(lon(x + px / 256)), ...f64(lat(y + py / 256)));
  return new Uint8Array(bytes);
}

describe("instanceTile", () => {
  it("turns a tile's instances into rings in the pixels of that tile", () => {
    const tile = instanceTile([{ instance_id: 1, geometry: square(300, 400, [10, 20, 50, 60]) }], 300, 400);
    expect(tile.kind).toBe("vector");
    const ring = tile.buildings[0]?.rings[0] ?? [];
    expect(ring).toHaveLength(5);
    ring.forEach(([px, py], i) => {
      expect(px).toBeCloseTo([10, 50, 50, 10, 10][i] ?? NaN, 3);
      expect(py).toBeCloseTo([20, 20, 60, 60, 20][i] ?? NaN, 3);
    });
  });

  it("keeps the instances of neighbouring tiles apart in colour, and skips what is not geometry", () => {
    const a = instanceTile([{ instance_id: 1, geometry: square(300, 400, [0, 0, 8, 8]) }], 300, 400);
    const b = instanceTile([{ instance_id: 1, geometry: square(301, 400, [0, 0, 8, 8]) }], 301, 400);
    expect(a.buildings[0]?.osmId).not.toBe(b.buildings[0]?.osmId);
    expect(instanceTile([{ instance_id: 2, geometry: "nope" }], 300, 400).buildings).toEqual([]);
    expect(instanceTile(undefined, 300, 400).buildings).toEqual([]);
    expect(instanceTile([], 300, 400).buildings).toEqual([]);
  });
});
