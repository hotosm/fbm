import { describe, expect, it } from "vitest";

import { foreground } from "@/core/diff";
import { lat, lon, TILE_PX } from "@/core/tile";

import { vectorize } from "./dataset";

// a feature collection with one rectangle, given in pixels of tile (x, y)
function tileGeojson(x: number, y: number, rect: [number, number, number, number]): string {
  const [x0, y0, x1, y1] = rect;
  const pt = (px: number, py: number): [number, number] => [lon(x + px / TILE_PX), lat(y + py / TILE_PX)];
  return JSON.stringify({
    features: [
      {
        geometry: { type: "Polygon", coordinates: [[pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1), pt(x0, y0)]] },
        properties: { osm_type: "ways_poly", osm_id: 42 },
      },
    ],
  });
}

describe("ground truth geometry from one tile's geojson", () => {
  it("gives the building's corners in the tile's pixels, and covers the pixels inside them", () => {
    const g = tileGeojson(1000, 2000, [20, 30, 120, 90]);
    const v = vectorize(g, 1000, 2000);
    expect(v).toMatchObject({ kind: "vector", x: 1000, y: 2000 });
    expect(v.buildings).toHaveLength(1);
    expect(v.buildings[0]?.osmId).toBe(42);
    const corners = v.buildings[0]?.rings[0] ?? [];
    expect(corners[0]?.[0]).toBeCloseTo(20, 4);
    expect(corners[0]?.[1]).toBeCloseTo(30, 4);
    expect(corners[2]?.[0]).toBeCloseTo(120, 4);
    const covered = foreground(v);
    expect(covered[50 * TILE_PX + 60]).toBe(1);
    expect(covered[10 * TILE_PX + 5]).toBe(0);
  });

  it("leaves the cut along a clipped tile border out of the outline", () => {
    const whole = vectorize(tileGeojson(5, 5, [20, 30, 120, 90]), 5, 5).buildings[0];
    const cut = vectorize(tileGeojson(5, 5, [200, 30, 256, 90]), 5, 5).buildings[0];
    const sides = (b: typeof whole): number => (b?.edges ?? []).reduce((n, l) => n + l.length - 1, 0);
    expect(sides(whole)).toBe(4);
    expect(sides(cut)).toBe(3);
  });
});
