import { describe, expect, it } from "vitest";

import { diffTiles, foreground } from "./diff";
import { type ChannelTile, type LabelTile } from "./raster";
import { TILE_PX } from "./tile";

const channel = (size: number, levels: number, fill: (x: number, y: number) => number): ChannelTile => ({
  kind: "channel",
  size,
  levels,
  data: Uint8Array.from({ length: size * size }, (_, i) => fill(i % size, Math.floor(i / size))),
});

describe("foreground", () => {
  it("is empty for a missing tile", () => {
    expect(foreground(null).every((v) => v === 0)).toBe(true);
  });

  it("thresholds a channel at half its range and samples any resolution at 256 px", () => {
    // 2 x 2 grid, 16 levels: only the right column is at or above 8
    const f = foreground(channel(2, 16, (x) => (x === 1 ? 15 : 0)));
    expect(f[0]).toBe(0);
    expect(f[TILE_PX / 2 - 1]).toBe(0);
    expect(f[TILE_PX / 2]).toBe(1);
    expect(f[TILE_PX * TILE_PX - 1]).toBe(1);
  });

  it("treats any building label as foreground", () => {
    const label: LabelTile = { kind: "label", size: TILE_PX, data: new Uint16Array(TILE_PX * TILE_PX), buildings: [] };
    label.data[5] = 3;
    expect(foreground(label)[5]).toBe(1);
    expect(foreground(label)[6]).toBe(0);
  });
});

describe("diffTiles", () => {
  it("is null when neither side has the tile", () => {
    expect(diffTiles(null, null)).toBeNull();
  });

  it("colours agreement and one-sided pixels differently", () => {
    const a = channel(2, 16, (x, y) => (y === 0 ? 15 : 0)); // top row
    const b = channel(2, 16, (x) => (x === 0 ? 15 : 0)); // left column
    const d = diffTiles(a, b);
    const at = (x: number, y: number): number[] => [
      ...(d?.data.slice((y * TILE_PX + x) * 4, (y * TILE_PX + x) * 4 + 4) ?? []),
    ];
    expect(at(0, 0)).toEqual([74, 222, 128, 150]); // both
    expect(at(TILE_PX - 1, 0)).toEqual([255, 140, 0, 210]); // only A
    expect(at(0, TILE_PX - 1)).toEqual([0, 170, 255, 210]); // only B
    expect(at(TILE_PX - 1, TILE_PX - 1)).toEqual([0, 0, 0, 0]); // neither
  });

  it("shows the other side alone when one tile is missing", () => {
    const a = channel(2, 16, () => 15);
    expect(diffTiles(a, null)?.data[3]).toBe(210);
  });
});
