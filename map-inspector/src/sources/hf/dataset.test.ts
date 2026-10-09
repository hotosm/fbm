import { describe, expect, it } from "vitest";

import { lat, lon, TILE_PX } from "@/core/tile";

import { vectorize } from "./dataset";

const X = 361313;
const Y = 199746;

// WKB of a polygon given in pixels of tile (X, Y), laid out as the dataset's writer does (little endian, 2D)
function wkb(ring: [number, number][]): Uint8Array {
  const buf = new DataView(new ArrayBuffer(5 + 4 + 4 + ring.length * 16));
  buf.setUint8(0, 1);
  buf.setUint32(1, 3, true);
  buf.setUint32(5, 1, true);
  buf.setUint32(9, ring.length, true);
  ring.forEach(([px, py], i) => {
    buf.setFloat64(13 + i * 16, lon(X + px / TILE_PX), true);
    buf.setFloat64(21 + i * 16, lat(Y + py / TILE_PX), true);
  });
  return new Uint8Array(buf.buffer);
}
const closed = (pts: [number, number][]): [number, number][] => [...pts, pts[0] ?? [0, 0]];
const sides = (b: ReturnType<typeof vectorize>["buildings"][number]): number =>
  b.edges.reduce((n, l) => n + l.length - 1, 0);

describe("vectorize", () => {
  it("puts a building's corners in the pixels of its tile", () => {
    const geometry = wkb(
      closed([
        [20, 30],
        [120, 30],
        [120, 90],
        [20, 90],
      ]),
    );
    const v = vectorize([{ osmId: 42, geometry }], X, Y);
    expect(v).toMatchObject({ kind: "vector", x: X, y: Y });
    expect(v.buildings[0]?.osmId).toBe(42);
    const ring = v.buildings[0]?.rings[0] ?? [];
    expect(ring[0]?.[0]).toBeCloseTo(20, 3);
    expect(ring[0]?.[1]).toBeCloseTo(30, 3);
    expect(ring[2]?.[0]).toBeCloseTo(120, 3);
    expect(ring[2]?.[1]).toBeCloseTo(90, 3);
  });

  it("outlines a building inside the tile on all four sides", () => {
    const v = vectorize(
      [
        {
          osmId: 1,
          geometry: wkb(
            closed([
              [20, 30],
              [120, 30],
              [120, 90],
              [20, 90],
            ]),
          ),
        },
      ],
      X,
      Y,
    );
    expect(v.buildings[0] && sides(v.buildings[0])).toBe(4);
  });

  it("leaves the cut along the tile border out of the outline", () => {
    // a building cut off at the tile's east edge: its x = 256 side is where the tile ended, not a wall
    const v = vectorize(
      [
        {
          osmId: 1,
          geometry: wkb(
            closed([
              [200, 30],
              [256, 30],
              [256, 90],
              [200, 90],
            ]),
          ),
        },
      ],
      X,
      Y,
    );
    expect(v.buildings[0] && sides(v.buildings[0])).toBe(3);
  });

  it("has no buildings for a tile without any", () => {
    expect(vectorize([], X, Y).buildings).toEqual([]);
  });
});
