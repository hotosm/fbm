import type { Feature, FeatureCollection, Geometry, Position } from "geojson";

import { lat, lon, toTile, ZOOM } from "./tile";

// in-browser inference of the by-dataset model (frozen DINOv3 ViT-S/16 + decoder, exported to ONNX by scripts/export_web_onnx.py): the
// options that can be compared, the z19 tiles of a view in the order they are worked on, and the pixel -> lon/lat arithmetic

export type Variant = "fp32" | "fp16" | "int8" | "int8conv";
export type Runtime = "webgpu" | "wasm";
// a: Rust/wasm instances + Rust simplified polygons; b: Rust/wasm exact pixel polygons; c: Pyodide, the repo's own Python end to end
// (instance_map + geo.vectorise with regular.outlines, the server's GeoJSON); d: Rust instances (bit-identical to Python) + Pyodide outlines
export type PostMode = "rust" | "rust-exact" | "pyodide" | "hybrid";

export const VARIANTS: readonly Variant[] = ["fp32", "fp16", "int8", "int8conv"];
export const POST_MODES: readonly { readonly id: PostMode; readonly label: string; readonly hint: string }[] = [
  {
    id: "hybrid",
    label: "Regularised",
    hint: "Rust instances (bit-identical) + Pyodide regular.outlines: the server's GeoJSON, faster than all-Pyodide",
  },
  {
    id: "pyodide",
    label: "Regularised (Pyodide)",
    hint: "Pyodide: postprocess_vector + regular.py unchanged (the server's GeoJSON)",
  },
  { id: "rust", label: "Rust simplified", hint: "Rust/wasm instances + coverage-aware simplified polygons, not regularised" },
  {
    id: "rust-exact",
    label: "Rust exact",
    hint: "Rust/wasm instances + exact pixel-edge polygons (= rasterio shapes), not regularised",
  },
];
export const usesPyodide = (p: PostMode): boolean => p === "pyodide" || p === "hybrid";

export interface InferenceConfig {
  readonly variant: Variant;
  readonly runtime: Runtime;
  // WASM threads; WebGPU also runs a few ops on the CPU, but its timing is about the GPU, so the count is not part of its identity there
  readonly threads: number;
  readonly post: PostMode;
}

// the model's half of a configuration: a new one needs a new session (and a new worker, since ORT's thread count is fixed at start)
export const modelKey = (c: InferenceConfig): string =>
  c.runtime === "wasm" ? `${c.variant}/wasm/${c.threads}t` : `${c.variant}/webgpu`;
export const configKey = (c: InferenceConfig): string => `${modelKey(c)}/${c.post}`;
export const configLabel = (c: InferenceConfig): string =>
  `${c.variant} · ${c.runtime === "wasm" ? `WASM ${c.threads}t` : "WebGPU"} · ${POST_MODES.find((p) => p.id === c.post)?.label ?? c.post}`;

// postprocessing settings of v0.4.1-lr-wide (its settings.json on the model hub); the Rust port and the Python read the same
export const POST_SETTINGS = {
  FOOTPRINT_INTERIOR: 0.73,
  FOOTPRINT_BORDER: 0.05,
  FLOW_STEPS: 155,
  FLOW_MIN_PX: 12,
  MIN_INSTANCE_AREA: 25,
} as const;
// the model's maps are 512 x 512 for a 256 px z19 tile
export const GRID = 512;

export interface XY {
  readonly x: number;
  readonly y: number;
}

export interface Bounds {
  readonly west: number;
  readonly south: number;
  readonly east: number;
  readonly north: number;
}

// the z19 tiles a view touches, nearest the view's centre first (distance between tile centres, in tiles); at most `limit` of them
export function viewTiles(b: Bounds, limit = 2048): XY[] {
  const n = 2 ** ZOOM;
  const nw = toTile(Math.min(b.north, 85.05), Math.max(b.west, -180));
  const se = toTile(Math.max(b.south, -85.05), Math.min(b.east, 180));
  const x0 = Math.max(0, Math.floor(nw.x));
  const x1 = Math.min(n - 1, Math.floor(se.x - 1e-9));
  const y0 = Math.max(0, Math.floor(nw.y));
  const y1 = Math.min(n - 1, Math.floor(se.y - 1e-9));
  const cx = (nw.x + se.x) / 2;
  const cy = (nw.y + se.y) / 2;
  const out: { x: number; y: number; d: number }[] = [];
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++) out.push({ x, y, d: Math.hypot(x + 0.5 - cx, y + 0.5 - cy) });
  out.sort((a, b2) => a.d - b2.d || a.y - b2.y || a.x - b2.x);
  return out.slice(0, limit).map(({ x, y }) => ({ x, y }));
}

// as predictions.geo.lonlat: pixel (px, py) of a grid x grid raster over z19 tile (x, y), y down
export function pixelToLonLat(px: number, py: number, x: number, y: number, grid = GRID): Position {
  return [lon(x + px / grid), lat(y + py / grid)];
}

const mapRings = (rings: Position[][], f: (p: Position) => Position): Position[][] => rings.map((r) => r.map(f));

// a FeatureCollection in pixel coordinates (the Rust output) moved onto the map
export function featuresToLonLat(fc: FeatureCollection, x: number, y: number, grid = GRID): Feature[] {
  const f = (p: Position): Position => pixelToLonLat(p[0] ?? 0, p[1] ?? 0, x, y, grid);
  return fc.features.map((feat) => {
    const g = feat.geometry;
    let geometry: Geometry = g;
    if (g.type === "Polygon") geometry = { type: "Polygon", coordinates: mapRings(g.coordinates, f) };
    else if (g.type === "MultiPolygon")
      geometry = { type: "MultiPolygon", coordinates: g.coordinates.map((poly) => mapRings(poly, f)) };
    return { ...feat, geometry };
  });
}

// the outline of a z19 tile, for drawing which tiles are queued, running and done
export function tilePolygon(t: XY): Position[][] {
  const ring: Position[] = [
    [lon(t.x), lat(t.y)],
    [lon(t.x + 1), lat(t.y)],
    [lon(t.x + 1), lat(t.y + 1)],
    [lon(t.x), lat(t.y + 1)],
    [lon(t.x), lat(t.y)],
  ];
  return [ring];
}

export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? (s[m] ?? null) : ((s[m - 1] ?? 0) + (s[m] ?? 0)) / 2;
}

export interface Job extends XY {
  readonly key: string;
}

// which tiles to work on next. Only `limit` jobs are ever handed out at once; the rest wait here as a list that is replaced whenever the
// view moves, so jobs that left the view are dropped before they start, and the tiles now in view (nearest the centre first) go next.
// Jobs already handed out run to the end and are not handed out again until finished
export class TileScheduler {
  private pending: Job[] = [];
  private readonly running = new Set<string>();
  dropped = 0;

  constructor(public limit: number) {}

  // the jobs of the current view in priority order; `done` ones (cached) are skipped
  setWanted(jobs: readonly Job[], done: (key: string) => boolean): void {
    const next = jobs.filter((j) => !done(j.key) && !this.running.has(j.key));
    const keep = new Set(next.map((j) => j.key));
    this.dropped += this.pending.filter((j) => !keep.has(j.key)).length;
    this.pending = next;
  }

  // the jobs to start now, so that at most `limit` run
  take(): Job[] {
    const out: Job[] = [];
    while (this.running.size < this.limit) {
      const j = this.pending.shift();
      if (!j) break;
      this.running.add(j.key);
      out.push(j);
    }
    return out;
  }

  finish(key: string): void {
    this.running.delete(key);
  }

  get inFlight(): number {
    return this.running.size;
  }

  get queued(): number {
    return this.pending.length;
  }

  isRunning(key: string): boolean {
    return this.running.has(key);
  }

  get queuedJobs(): readonly Job[] {
    return this.pending;
  }
}
