import { describe, expect, it } from "vitest";

import { GRID, gridLines, type Patch, patchAt, patchCentre, patchKey, patchRing } from "./patches";
import { lat, lon } from "./tile";

const p: Patch = { project: 16876, x: 320746, y: 265764, row: 5, col: 31 };

describe("patches", () => {
  it("finds the patch of a position inside it", () => {
    const c = patchCentre(p);
    expect(patchAt(p.project, c.lat, c.lon)).toEqual(p);
  });

  it("clamps the tile's last row and column", () => {
    const q = patchAt(1, lat(10 + 1 - 1e-6), lon(20 + 1 - 1e-6));
    expect(q).toMatchObject({ x: 20, y: 10, row: GRID - 1, col: GRID - 1 });
  });

  it("makes a closed ring of the four corners", () => {
    const ring = patchRing(p);
    expect(ring).toHaveLength(5);
    expect(ring[0]).toEqual(ring[4]);
    // north-west corner of column 31 of the tile is 31/32 of the way across it
    expect(ring[0]?.[0]).toBeCloseTo(lon(p.x + 31 / GRID), 9);
    expect(ring[0]?.[1]).toBeGreaterThan(ring[2]?.[1] ?? 0); // north is above south
  });

  it("keys a patch by project, tile and cell", () => {
    expect(patchKey(p)).toBe("16876/320746/265764/5/31");
  });
});

describe("gridLines", () => {
  const c = patchCentre(p);
  const view = { west: c.lon - 0.0005, east: c.lon + 0.0005, south: c.lat - 0.0004, north: c.lat + 0.0004 };

  it("draws a line at every patch boundary and flags tile borders", () => {
    const g = gridLines(view);
    expect(g).not.toBeNull();
    const tileBorders = g?.features.filter((f) => f.properties.tile) ?? [];
    expect(tileBorders.length).toBeGreaterThan(0);
    expect(g?.features.length).toBeLessThan(200);
  });

  it("gives up when zoomed far out", () => {
    expect(gridLines({ west: c.lon - 1, east: c.lon + 1, south: c.lat - 1, north: c.lat + 1 })).toBeNull();
  });
});
