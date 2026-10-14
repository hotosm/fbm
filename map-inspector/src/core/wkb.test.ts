import { describe, expect, it } from "vitest";

import { parseWkb } from "./wkb";

// the bytes shapely.to_wkb gives for these geometries, written out by hand so the parser is checked against the format, not itself
function polygonBytes(rings: number[][][]): number[] {
  const out: number[] = [1, 3, 0, 0, 0, ...u32(rings.length)];
  for (const ring of rings) {
    out.push(...u32(ring.length));
    for (const [x = 0, y = 0] of ring) out.push(...f64(x), ...f64(y));
  }
  return out;
}
const u32 = (n: number): number[] => [...new Uint8Array(new Uint32Array([n]).buffer)];
const f64 = (n: number): number[] => [...new Uint8Array(new Float64Array([n]).buffer)];

const outer = [
  [0, 0],
  [4, 0],
  [4, 4],
  [0, 4],
  [0, 0],
];
const hole = [
  [1, 1],
  [1, 2],
  [2, 2],
  [2, 1],
  [1, 1],
];

describe("parseWkb", () => {
  it("reads a polygon with its hole", () => {
    const [p] = parseWkb(Uint8Array.from(polygonBytes([outer, hole])));
    expect(p?.length).toBe(2);
    expect(p?.[0]).toEqual(outer);
    expect(p?.[1]).toEqual(hole);
  });

  it("reads each polygon of a multipolygon", () => {
    const bytes = [1, 6, 0, 0, 0, ...u32(2), ...polygonBytes([outer]), ...polygonBytes([hole])];
    const polys = parseWkb(Uint8Array.from(bytes));
    expect(polys).toHaveLength(2);
    expect(polys[1]?.[0]).toEqual(hole);
  });

  it("reads from the middle of a larger buffer", () => {
    const bytes = Uint8Array.from([9, 9, ...polygonBytes([outer]), 9]);
    expect(parseWkb(bytes.subarray(2, bytes.length - 1))[0]?.[0]).toEqual(outer);
  });

  // a point and a line as shapely.to_wkb gives them
  const line = [1, 2, 0, 0, 0, ...u32(2), ...f64(5), ...f64(5), ...f64(6), ...f64(6)];
  const point = [1, 1, 0, 0, 0, ...f64(7), ...f64(8)];
  const collection = (...members: number[][]): number[] => [1, 7, 0, 0, 0, ...u32(members.length), ...members.flat()];

  it("keeps the polygons of a collection and leaves out its lines", () => {
    const multi = [1, 6, 0, 0, 0, ...u32(2), ...polygonBytes([outer]), ...polygonBytes([hole])];
    const polys = parseWkb(Uint8Array.from(collection(multi, line, [1, 5, 0, 0, 0, ...u32(2), ...line, ...line])));
    expect(polys).toHaveLength(2);
    expect(polys[0]?.[0]).toEqual(outer);
    expect(polys[1]?.[0]).toEqual(hole);
  });

  it("reads a polygon that comes after a line or a point in a collection, and a collection inside one", () => {
    expect(parseWkb(Uint8Array.from(collection(line, point, polygonBytes([outer]))))[0]?.[0]).toEqual(outer);
    expect(parseWkb(Uint8Array.from(collection(collection(line, polygonBytes([hole])))))[0]?.[0]).toEqual(hole);
    expect(parseWkb(Uint8Array.from(collection(line)))).toEqual([]);
  });

  it("refuses what it does not know", () => {
    expect(() => parseWkb(Uint8Array.from(line))).toThrow(/not a polygon/);
    expect(() => parseWkb(Uint8Array.from(collection([1, 8, 0, 0, 0])))).toThrow(/not a polygon/);

    expect(() => parseWkb(Uint8Array.from([1, 1, 0, 0, 0, ...f64(1), ...f64(2)]))).toThrow(/not a polygon/);
    expect(() => parseWkb(Uint8Array.from([0, 0, 0, 0, 3]))).toThrow(/big-endian/);
  });
});
