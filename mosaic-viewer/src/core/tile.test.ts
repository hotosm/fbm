import { describe, expect, it } from "vitest";

import { unpack } from "./quant";
import { fillPolygon } from "./rasterize";
import { lat, lon, toTile } from "./tile";

describe("tile math", () => {
  it("round-trips a position through tile coordinates", () => {
    const t = toTile(lat(199746), lon(361313));
    expect(t.x).toBeCloseTo(361313, 6);
    expect(t.y).toBeCloseTo(199746, 6);
  });
});

describe("unpack", () => {
  it("splits 4-bit values high nibble first", () => {
    expect([...unpack(Uint8Array.of(0x1f, 0xa0), 16, 2).subarray(0, 4)]).toEqual([1, 15, 10, 0]);
  });
  it("reads 5-bit values across byte boundaries", () => {
    // 31, 0, 17, 5 -> 11111 00000 10001 00101
    expect([...unpack(Uint8Array.of(0b11111000, 0b00100010, 0b01010000), 32, 2)]).toEqual([31, 0, 17, 5]);
  });
});

describe("fillPolygon", () => {
  it("fills pixels whose centre is inside, leaving holes empty", () => {
    const out = new Uint16Array(16);
    fillPolygon(
      [
        [
          [0, 0],
          [4, 0],
          [4, 4],
          [0, 4],
        ],
        [
          [1, 1],
          [3, 1],
          [3, 3],
          [1, 3],
        ],
      ],
      4,
      7,
      out,
    );
    expect([...out]).toEqual([7, 7, 7, 7, 7, 0, 0, 7, 7, 0, 0, 7, 7, 7, 7, 7]);
  });
});
