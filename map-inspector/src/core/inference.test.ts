import { describe, expect, it } from "vitest";

import {
  busyMs,
  cellBox,
  configKey,
  featureCentre,
  featuresToLonLat,
  type Job,
  median,
  modelFiles,
  modelKey,
  pixelToLonLat,
  shiftFeatures,
  tilePolygon,
  TileScheduler,
  viewCells,
  viewTiles,
  windowOrigin,
} from "./inference";
import { lat, lon } from "./tile";

const job = (x: number, y = 0): Job => ({ x, y, key: `${x}/${y}` });

describe("pixelToLonLat", () => {
  // the values of predictions.geo.lonlat for the same points (numpy, float64)
  it("matches predictions.geo.lonlat", () => {
    const cases: [number, number, number, number][] = [
      [100.5, 37.25, 38.30259449779987, -0.3131587485106132],
      [0, 0, 38.302459716796875, -0.3131087931137685],
      [512, 512, 38.30314636230469, -0.31379542834617924],
    ];
    for (const [px, py, lo, la] of cases) {
      const [x, y] = pixelToLonLat(px, py, 317926, 262600);
      expect(x).toBeCloseTo(lo, 12);
      expect(y).toBeCloseTo(la, 12);
    }
  });

  it("moves every ring of a pixel FeatureCollection", () => {
    const [f] = featuresToLonLat(
      {
        type: "FeatureCollection",
        features: [
          {
            type: "Feature",
            properties: { id: 1 },
            geometry: {
              type: "MultiPolygon",
              coordinates: [
                [
                  [
                    [0, 0],
                    [512, 0],
                    [512, 512],
                    [0, 0],
                  ],
                ],
              ],
            },
          },
        ],
      },
      10,
      20,
    );
    expect(f?.properties).toEqual({ id: 1 });
    expect(f?.geometry).toEqual({
      type: "MultiPolygon",
      coordinates: [
        [
          [
            [lon(10), lat(20)],
            [lon(11), lat(20)],
            [lon(11), lat(21)],
            [lon(10), lat(20)],
          ],
        ],
      ],
    });
  });

  it("outlines a tile with its corners", () => {
    const ring = tilePolygon({ x: 3, y: 4 })[0]!;
    expect(ring).toHaveLength(5);
    expect(ring[2]).toEqual([lon(4), lat(5)]);
  });
});

describe("viewTiles", () => {
  it("lists the z19 tiles of a view, the centre first", () => {
    // 4 x 3 tiles: x 100..103, y 200..202
    const tiles = viewTiles({ west: lon(100.2), east: lon(103.8), north: lat(200.1), south: lat(202.9) });
    expect(tiles).toHaveLength(12);
    expect(new Set(tiles.map((t) => t.x))).toEqual(new Set([100, 101, 102, 103]));
    expect(new Set(tiles.map((t) => t.y))).toEqual(new Set([200, 201, 202]));
    // the centre is (102, 201.5): the two middle tiles of the middle row come before any corner
    expect(tiles.slice(0, 2).map((t) => t.y)).toEqual([201, 201]);
    expect(tiles.at(-1)?.y).not.toBe(201);
  });

  it("caps the count", () => {
    expect(viewTiles({ west: lon(0), east: lon(50), north: lat(0), south: lat(50) }, 10)).toHaveLength(10);
  });
});

describe("TileScheduler", () => {
  it("hands out at most `limit` jobs, nearest first", () => {
    const s = new TileScheduler(2);
    s.setWanted([job(1), job(2), job(3)], () => false);
    expect(s.take().map((j) => j.x)).toEqual([1, 2]);
    expect(s.take()).toEqual([]);
    expect(s.inFlight).toBe(2);
    s.finish("1/0");
    expect(s.take().map((j) => j.x)).toEqual([3]);
  });

  it("drops queued jobs that left the view, so the new view goes next", () => {
    const s = new TileScheduler(1);
    s.setWanted([job(1), job(2), job(3), job(4)], () => false);
    expect(s.take().map((j) => j.x)).toEqual([1]);
    // panned: only 4 and 5 are still in view; 1 runs on, 2 and 3 are dropped
    s.setWanted([job(5), job(4), job(1)], () => false);
    expect(s.dropped).toBe(2);
    expect(s.queuedJobs.map((j) => j.x)).toEqual([5, 4]);
    s.finish("1/0");
    expect(s.take().map((j) => j.x)).toEqual([5]);
  });

  it("skips cached jobs and never hands out a running one twice", () => {
    const s = new TileScheduler(3);
    s.setWanted([job(1), job(2)], (k) => k === "2/0");
    expect(s.take().map((j) => j.x)).toEqual([1]);
    s.setWanted([job(1), job(2)], (k) => k === "2/0");
    expect(s.take()).toEqual([]);
    expect(s.isRunning("1/0")).toBe(true);
  });

  it("an empty view (zoomed out) drops everything queued", () => {
    const s = new TileScheduler(1);
    s.setWanted([job(1), job(2), job(3)], () => false);
    s.take();
    s.setWanted([], () => false);
    expect(s.queued).toBe(0);
    expect(s.dropped).toBe(2);
    expect(s.inFlight).toBe(1);
  });
});

describe("helpers", () => {
  it("median", () => {
    expect(median([])).toBeNull();
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
  });

  it("encoder and decoder are part of the model's identity", () => {
    const c = {
      encoder: "dinov3",
      decoder: "vit320-lite",
      variant: "fp16",
      runtime: "webgpu",
      threads: 4,
      regularise: false,
      stride: 256,
    } as const;
    expect(modelKey({ ...c, encoder: "distilled" })).not.toBe(modelKey(c));
    expect(modelKey({ ...c, decoder: "lr-wide" })).not.toBe(modelKey(c));
    expect(modelFiles({ encoder: "distilled", decoder: "lr-wide" }).settings).toBe(
      modelFiles({ encoder: "dinov3", decoder: "lr-wide" }).settings,
    );
  });

  it("thread count is part of a WASM configuration only", () => {
    expect(
      configKey({
        encoder: "dinov3",
        decoder: "vit320-lite",
        variant: "fp16",
        runtime: "webgpu",
        threads: 4,
        regularise: false,
        stride: 256,
      }),
    ).toBe(
      configKey({
        encoder: "dinov3",
        decoder: "vit320-lite",
        variant: "fp16",
        runtime: "webgpu",
        threads: 8,
        regularise: false,
        stride: 256,
      }),
    );
    expect(
      configKey({
        encoder: "dinov3",
        decoder: "vit320-lite",
        variant: "fp16",
        runtime: "wasm",
        threads: 4,
        regularise: false,
        stride: 256,
      }),
    ).not.toBe(
      configKey({
        encoder: "dinov3",
        decoder: "vit320-lite",
        variant: "fp16",
        runtime: "wasm",
        threads: 8,
        regularise: false,
        stride: 256,
      }),
    );
  });
});

describe("busyMs", () => {
  it("adds up the time any interval was open, overlaps once", () => {
    expect(busyMs([])).toBe(0);
    expect(busyMs([[0, 10]])).toBe(10);
    expect(
      busyMs([
        [5, 15],
        [0, 10],
        [30, 40],
        [32, 35],
      ]),
    ).toBe(25);
  });
});

describe("strided windows", () => {
  it("centres a 256 px window on each cell", () => {
    expect(windowOrigin({ x: 10, y: 3 }, 192)).toEqual({ x: 10 * 192 - 32, y: 3 * 192 - 32 });
    expect(windowOrigin({ x: 10, y: 3 }, 256)).toEqual({ x: 2560, y: 768 });
    expect(cellBox({ x: 4, y: 1 }, 192)).toEqual([3, 0.75, 3.75, 1.5]);
  });

  it("lists the cells of a view, stride 256 being the tiles", () => {
    const b = { west: lon(100.2), east: lon(103.8), north: lat(200.1), south: lat(202.9) };
    expect(viewCells(b, 256)).toEqual(viewTiles(b));
    // tiles 100..103 = px 25600..26623 -> cells 133..138 at 192 px (100.2 * 256 / 192 = 133.6, 103.8 * 256 / 192 = 138.4)
    const xs = new Set(viewCells(b, 192).map((c) => c.x));
    expect([...xs].sort((a, c) => a - c)).toEqual([133, 134, 135, 136, 137, 138]);
  });

  it("moves features by fractional tiles and finds their centre", () => {
    const ring = [
      [lon(100.25), lat(200.25)],
      [lon(100.75), lat(200.25)],
      [lon(100.75), lat(200.75)],
      [lon(100.25), lat(200.75)],
      [lon(100.25), lat(200.25)],
    ];
    const f = { type: "Feature" as const, properties: {}, geometry: { type: "Polygon" as const, coordinates: [ring] } };
    const c = featureCentre(f)!;
    expect(c.x).toBeCloseTo(100.5, 9);
    expect(c.y).toBeCloseTo(200.5, 9);
    const [moved] = shiftFeatures([f], 0.125, -0.25);
    const m = featureCentre(moved!)!;
    expect(m.x).toBeCloseTo(100.625, 9);
    expect(m.y).toBeCloseTo(200.25, 9);
  });
});
