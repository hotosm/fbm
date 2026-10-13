import { describe, expect, it } from "vitest";

import { type Rings } from "./geometry";
import { type Consts, distance, fit, iouSurface, rasterise, shift, signal } from "./match";

const box = (x0: number, y0: number, x1: number, y1: number): Rings => [
  [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ],
];

const rows = (m: Uint8Array, w: number): string[] =>
  Array.from({ length: m.length / w }, (_, r) => m.slice(r * w, (r + 1) * w).join(""));

const grid6 = { w: 6, h: 6, x0: 0, y0: 0 };

// the expected values come from rasterio and the pipeline's _iou_surface on the same shapes
describe("rasterise", () => {
  it("burns the pixels whose centre is inside", () => {
    expect(rasterise([box(1, 1, 5, 5)], grid6).reduce((s, v) => s + v, 0)).toBe(16);
  });

  it("leaves holes out", () => {
    const ring = box(2, 2, 4, 4)[0] ?? [];
    expect(rows(rasterise([[...box(0, 0, 6, 6), ring]], grid6), 6)).toEqual([
      "111111",
      "111111",
      "110011",
      "110011",
      "111111",
      "111111",
    ]);
  });

  it("takes a centre on the edge on the right and the top, as rasterio does", () => {
    expect(rows(rasterise([box(1.5, 1.5, 3.5, 3.5)], grid6), 6)).toEqual([
      "000000",
      "001100",
      "001100",
      "000000",
      "000000",
      "000000",
    ]);
    const triangle: Rings = [
      [
        [0.5, 0.5],
        [4.5, 0.5],
        [0.5, 4.5],
      ],
    ];
    expect(rows(rasterise([triangle], grid6), 6).slice(0, 5)).toEqual([
      "011110",
      "011100",
      "011000",
      "010000",
      "000000",
    ]);
  });

  it("places the grid at its origin", () => {
    const m = rasterise([box(0, 0, 2, 2)], { w: 4, h: 4, x0: -1, y0: -1 });
    expect(rows(m, 4)).toEqual(["0000", "0110", "0110", "0000"]);
  });
});

const consts: Consts = { size: 32, max_shift_m: 1.2, min_shift_gain: 0.02, fit_min_gain: 0.05 };
const mpp = [0.3, 0.3] as const; // k = 4 px

describe("shift", () => {
  const labels = [box(10, 10, 20, 20), box(2, 25, 6, 29)];
  const predicted = [box(13, 8, 23, 18), box(26, 0, 30, 4)];

  it("measures the IoU of every shift", () => {
    const k = 4;
    const pm = rasterise(predicted, { w: 32, h: 32, x0: 0, y0: 0 });
    const lm = rasterise(labels, { w: 40, h: 40, x0: -k, y0: -k });
    const surf = iouSurface(lm, pm, 32, 32, k);
    expect(surf[4 * 9 + 4]).toBeCloseTo(0.3181818, 6); // no shift
    expect(surf[0]).toBeCloseTo(0.12, 6); // dx = dy = -4
    expect(surf[4 * 9 + 7]).toBeCloseTo(0.5263158, 6); // dx = 3, dy = 0
  });

  it("moves the labels onto the model's buildings", () => {
    const prob = new Float32Array(32 * 32).fill(0.5);
    const s = shift(labels, predicted, mpp, consts, prob);
    expect([s.dx, s.dy]).toEqual([3, -2]);
    expect(s.iou_before).toBeCloseTo(0.3181818, 6);
    expect(s.iou_after).toBeCloseTo(0.7575758, 6);
    expect(s.signals).toEqual([0.5, 0.5]);
  });

  it("has nothing to align without buildings", () => {
    const s = shift([], [], mpp, consts, new Float32Array(32 * 32));
    expect(s).toEqual({ dx: 0, dy: 0, iou_before: null, iou_after: null });
  });

  it("keeps the labels when no shift gains enough", () => {
    const s = shift([box(10, 10, 20, 20)], [box(10, 10, 20, 20)], mpp, consts, new Float32Array(32 * 32));
    expect([s.dx, s.dy, s.iou_before, s.iou_after]).toEqual([0, 0, 1, 1]);
  });
});

describe("fit", () => {
  it("moves a label onto the building it lies on most", () => {
    const label = box(10.3, 10.2, 19.6, 19.7);
    const s = fit(label, [box(12, 7.5, 22, 17.5), box(0, 0, 3, 3), box(40, 40, 44, 44)], mpp, consts);
    expect([s.dx, s.dy]).toEqual([2, -3]);
    expect(s.iou_before).toBeCloseTo(0.3888889, 6);
    expect(s.iou_after).toBe(1);
  });

  it("finds nothing near a lone label", () => {
    expect(fit(box(10, 10, 20, 20), [box(40, 40, 44, 44)], mpp, consts).iou_before).toBeNull();
  });
});

describe("signal and distance", () => {
  it("averages the probability over the polygon", () => {
    const prob = new Float32Array(32 * 32).map((_, i) => (i % 32 < 16 ? 1 : 0));
    expect(signal(box(14, 0, 18, 2), prob, 32)).toBe(0.5);
    expect(signal(box(40, 40, 44, 44), prob, 32)).toBeNull();
  });

  it("measures between polygons", () => {
    expect(distance(box(0, 0, 2, 2), box(5, 0, 7, 2))).toBe(3);
    expect(distance(box(0, 0, 10, 10), box(2, 2, 4, 4))).toBe(0);
    expect(distance(box(0, 0, 2, 2), box(1, 1, 3, 3))).toBe(0);
  });
});
