import { describe, expect, it } from "vitest";

import {
  area,
  bbox,
  centroid,
  contains,
  coveredBy,
  insertPoint,
  overlaps,
  rectFrom3,
  removePoint,
  type Rings,
  rotate,
  scale,
  translate,
} from "./geometry";

const square: Rings = [
  [
    [0, 0],
    [10, 0],
    [10, 10],
    [0, 10],
  ],
];

describe("geometry", () => {
  it("measures a square", () => {
    expect(area(square)).toBe(100);
    expect(centroid(square)).toEqual([5, 5]);
    expect(bbox(square)).toEqual({ x0: 0, y0: 0, x1: 10, y1: 10 });
  });

  it("subtracts holes", () => {
    const hole = [
      [2, 2],
      [4, 2],
      [4, 4],
      [2, 4],
    ] as const;
    expect(area([...square, hole])).toBe(96);
    expect(contains([...square, hole], [3, 3])).toBe(false);
    expect(contains([...square, hole], [6, 6])).toBe(true);
  });

  it("moves, rotates and scales", () => {
    expect(translate(square, 2, -1)[0]![0]).toEqual([2, -1]);
    const turned = rotate(square, [5, 5], Math.PI / 2);
    expect(area(turned)).toBeCloseTo(100);
    expect(turned[0]![0]![0]).toBeCloseTo(10);
    expect(turned[0]![0]![1]).toBeCloseTo(0);
    expect(area(scale(square, [0, 0], 2, 0.5))).toBe(100);
  });

  it("keeps three points in a ring", () => {
    const four = insertPoint(square, 0, 1, [5, -2]);
    expect(four[0]).toHaveLength(5);
    const tri = removePoint(removePoint(square, 0, 0), 0, 0);
    expect(tri[0]).toHaveLength(3);
  });

  it("draws a rectangle from three of its corners", () => {
    const r = rectFrom3([0, 0], [10, 0], [10, 4]);
    expect(area([r])).toBeCloseTo(40);
    expect(r[3]).toEqual([0, 4]);
  });

  it("tells overlapping polygons apart", () => {
    expect(overlaps(square, translate(square, 5, 5))).toBe(true);
    expect(overlaps(square, translate(square, 20, 0))).toBe(false);
  });

  it("measures how much of a polygon others cover", () => {
    expect(coveredBy(square, [translate(square, 5, 0)])).toBeCloseTo(0.5, 1);
    expect(coveredBy(square, [translate(square, 9, 0)])).toBeLessThan(0.15);
    expect(coveredBy(square, [translate(square, 20, 0)])).toBe(0);
  });
});
