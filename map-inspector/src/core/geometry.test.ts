import { describe, expect, it } from "vitest";

import { realEdges } from "./geometry";

const segments = (lines: readonly (readonly unknown[])[]): number => lines.reduce((n, l) => n + l.length - 1, 0);

describe("realEdges", () => {
  it("keeps the whole outline of a building inside the tile", () => {
    const lines = realEdges([
      [10, 10],
      [50, 10],
      [50, 40],
      [10, 40],
    ]);
    expect(lines).toHaveLength(1);
    expect(segments(lines)).toBe(4);
  });

  it("leaves out the side that lies along the tile border", () => {
    // a building cut off at the right-hand edge of the tile: its x = 256 side is a cut, not a wall
    const lines = realEdges([
      [200, 10],
      [256, 10],
      [256, 40],
      [200, 40],
    ]);
    expect(segments(lines)).toBe(3);
  });

  it("keeps a side that merely touches the border at one end", () => {
    expect(
      segments(
        realEdges([
          [0, 20],
          [30, 5],
          [30, 40],
        ]),
      ),
    ).toBe(3);
  });
});

describe("realEdges with a closed ring", () => {
  it("does not count the repeated first point as a side of its own", () => {
    expect(
      segments(
        realEdges([
          [10, 10],
          [50, 10],
          [50, 40],
          [10, 40],
          [10, 10],
        ]),
      ),
    ).toBe(4);
  });
});
