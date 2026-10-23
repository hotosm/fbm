import type { Feature, FeatureCollection, Geometry, Position } from "geojson";

import { lat, lon, TILE_PX, toTile, ZOOM } from "./tile";

// in-browser inference of the by-dataset model (frozen DINOv3 ViT-S/16 or a student distilled from it, + the v0.4.1-lr-wide or
// -vit320-lite decoder, exported to ONNX by scripts/export_web_onnx.py): the options that can be compared, the z19 tiles of a view in
// the order they are worked on, and the pixel -> lon/lat arithmetic

export type Variant = "fp32" | "fp16" | "int8" | "int8conv";
export type Runtime = "webgpu" | "wasm";
// the ViT: the official DINOv3 ViT-S/16, or the 6-block student distilled from it (distill-dinov3/, s6-spread)
export type Encoder = "dinov3" | "distilled";
// the trained decoder: v0.4.1-lr-wide (ViT at 512 px, wide decoder) or v0.4.1-vit320-lite (ViT at 320 px, light decoder)
export type Decoder = "lr-wide" | "vit320-lite";

export const VARIANTS: readonly Variant[] = ["fp32", "fp16", "int8", "int8conv"];
export const ENCODERS: readonly { id: Encoder; label: string }[] = [
  { id: "dinov3", label: "DINOv3" },
  { id: "distilled", label: "distilled" },
];
export const DECODERS: readonly { id: Decoder; label: string }[] = [
  { id: "lr-wide", label: "4.1w" },
  { id: "vit320-lite", label: "4.1w-fast" },
];

// postprocessing settings (the panoptic_tuned thresholds of each decoder's training run, from its hub postprocess.json); a student uses
// its decoder's
type PostSettings = Readonly<Record<string, number>>;
const LR_WIDE_POST: PostSettings = {
  FOOTPRINT_INTERIOR: 0.73,
  FOOTPRINT_BORDER: 0.05,
  FLOW_STEPS: 155,
  FLOW_MIN_PX: 12,
  MIN_INSTANCE_AREA: 25,
};
// v0.4.1-vit320-lite: training run trn-20261021-225837-1b2
const VIT320_LITE_POST: PostSettings = {
  FOOTPRINT_INTERIOR: 0.78,
  FOOTPRINT_BORDER: 0.01,
  FLOW_STEPS: 156,
  FLOW_MIN_PX: 12,
  MIN_INSTANCE_AREA: 25,
};

// each encoder x decoder: its folder of model_<variant>.onnx (under public/models/ in dev, or VITE_INFERENCE_MODELS), its folder on
// Hugging Face (LundAISociety/dinov3-building-segmenter-by-dataset, the same files; null = local only) and its postprocessing settings.
// The students (the s6-spread encoder + a hub decoder) were exported with scripts/export_web_onnx.py's Full, outside the repo
export interface ModelFiles {
  readonly folder: string;
  readonly hub: string | null;
  readonly settings: PostSettings;
}
export const MODEL_FILES: Readonly<Record<`${Encoder}/${Decoder}`, ModelFiles>> = {
  "dinov3/lr-wide": { folder: "v0.4.1-lr-wide", hub: "web-inference/v0.4.1-lr-wide", settings: LR_WIDE_POST },
  "dinov3/vit320-lite": {
    folder: "v0.4.1-vit320-lite",
    hub: "web-inference/v0.4.1-vit320-lite",
    settings: VIT320_LITE_POST,
  },
  "distilled/lr-wide": {
    folder: "student-s6-spread-lr-wide",
    hub: "web-inference/student-s6-spread-lr-wide",
    settings: LR_WIDE_POST,
  },
  "distilled/vit320-lite": {
    folder: "student-s6-spread",
    hub: "web-inference/student-s6-spread",
    settings: VIT320_LITE_POST,
  },
};
export const modelFiles = (c: Pick<InferenceConfig, "encoder" | "decoder">): ModelFiles =>
  MODEL_FILES[`${c.encoder}/${c.decoder}`];
const decoderLabel = (d: Decoder): string => DECODERS.find((x) => x.id === d)?.label ?? d;

export interface InferenceConfig {
  readonly encoder: Encoder;
  readonly decoder: Decoder;
  readonly variant: Variant;
  readonly runtime: Runtime;
  // WASM threads; WebGPU also runs a few ops on the CPU, but its timing is about the GPU, so the count is not part of its identity there
  readonly threads: number;
  // the postprocessing is the pipeline's own, in Rust/wasm (rust/): regular outlines as make-predictions writes them, or else the model's
  // instances as exact pixel-edge polygons (= rasterio shapes)
  readonly regularise: boolean;
  // px between the model's 256 px windows (see windowOrigin); 256 = one window per z19 tile, no overlap
  readonly stride: number;
}

// the model's half of a configuration: a new one needs a new session (and a new worker, since ORT's thread count is fixed at start)
export const modelKey = (c: InferenceConfig): string =>
  `${c.encoder}/${c.decoder}/` + (c.runtime === "wasm" ? `${c.variant}/wasm/${c.threads}t` : `${c.variant}/webgpu`);
export const configKey = (c: InferenceConfig): string =>
  `${modelKey(c)}/${c.regularise ? "regular" : "pixels"}/s${c.stride}`;
export const configLabel = (c: InferenceConfig): string =>
  `${c.encoder === "distilled" ? "distilled " : ""}${decoderLabel(c.decoder)} · ${c.variant} · ${c.runtime === "wasm" ? `WASM ${c.threads}t` : "WebGPU"}` +
  (c.regularise ? " · regularised" : "") +
  ` · stride ${c.stride}`;

// the model always sees a 256 px window (a z19 tile's size, so the imagery keeps the scale it was trained at). With stride s the windows
// lie s px apart, and each keeps only the buildings whose centre is in its middle s x s px, its cell: a building near a cell's edge still
// has (256 - s) / 2 px of imagery around it, instead of being cut at a tile edge. Cell (i, j) covers z19 pixels [i s, (i + 1) s)
export const STRIDES: readonly number[] = [256, 224, 192, 160, 128];
export const cellMargin = (stride: number): number => (TILE_PX - stride) / 2;
// the top-left of cell c's window, in z19 pixels (tile x * 256 + px)
export const windowOrigin = (c: XY, stride: number): XY => ({
  x: c.x * stride - cellMargin(stride),
  y: c.y * stride - cellMargin(stride),
});
// cell c in fractional z19 tile coordinates: [x0, y0, x1, y1)
export const cellBox = (c: XY, stride: number): [number, number, number, number] => [
  (c.x * stride) / TILE_PX,
  (c.y * stride) / TILE_PX,
  ((c.x + 1) * stride) / TILE_PX,
  ((c.y + 1) * stride) / TILE_PX,
];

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
export const viewTiles = (b: Bounds, limit = 2048): XY[] => viewCells(b, TILE_PX, limit);

// the same for the cells of a stride (viewTiles = stride 256)
export function viewCells(b: Bounds, stride: number, limit = 2048): XY[] {
  const k = TILE_PX / stride;
  const n = Math.ceil(2 ** ZOOM * k);
  const scale = (t: { x: number; y: number }): { x: number; y: number } => ({ x: t.x * k, y: t.y * k });
  const nw = scale(toTile(Math.min(b.north, 85.05), Math.max(b.west, -180)));
  const se = scale(toTile(Math.max(b.south, -85.05), Math.min(b.east, 180)));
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
export const tilePolygon = (t: XY): Position[][] => cellPolygon(t, TILE_PX);

export function cellPolygon(c: XY, stride: number): Position[][] {
  const [x0, y0, x1, y1] = cellBox(c, stride);
  const ring: Position[] = [
    [lon(x0), lat(y0)],
    [lon(x1), lat(y0)],
    [lon(x1), lat(y1)],
    [lon(x0), lat(y1)],
    [lon(x0), lat(y0)],
  ];
  return [ring];
}

// lon/lat positions moved by (dx, dy) z19 tiles (fractions allowed)
export function shiftFeatures(features: readonly Feature[], dx: number, dy: number): Feature[] {
  const f = (p: Position): Position => {
    const t = toTile(p[1] ?? 0, p[0] ?? 0);
    return [lon(t.x + dx), lat(t.y + dy)];
  };
  return features.map((feat) => {
    const g = feat.geometry;
    let geometry: Geometry = g;
    if (g.type === "Polygon") geometry = { type: "Polygon", coordinates: mapRings(g.coordinates, f) };
    else if (g.type === "MultiPolygon")
      geometry = { type: "MultiPolygon", coordinates: g.coordinates.map((poly) => mapRings(poly, f)) };
    return { ...feat, geometry };
  });
}

// where a building is, in fractional z19 tile coordinates: the area centroid of the outer ring of its largest polygon
export function featureCentre(feat: Feature): XY | null {
  const g = feat.geometry;
  const polys = g.type === "Polygon" ? [g.coordinates] : g.type === "MultiPolygon" ? g.coordinates : [];
  let best: XY | null = null;
  let bestArea = -1;
  for (const poly of polys) {
    const ring = (poly[0] ?? []).map((p) => toTile(p[1] ?? 0, p[0] ?? 0));
    // relative to the first vertex, so the products stay small (tile coordinates are ~1e5)
    const o = ring[0] ?? { x: 0, y: 0 };
    let a = 0;
    let cx = 0;
    let cy = 0;
    for (let i = 0; i + 1 < ring.length; i++) {
      const p = ring[i] ?? o;
      const q = ring[i + 1] ?? o;
      const [px, py, qx, qy] = [p.x - o.x, p.y - o.y, q.x - o.x, q.y - o.y];
      const cross = px * qy - qx * py;
      a += cross;
      cx += (px + qx) * cross;
      cy += (py + qy) * cross;
    }
    if (Math.abs(a) > bestArea && a !== 0) {
      bestArea = Math.abs(a);
      best = { x: o.x + cx / (3 * a), y: o.y + cy / (3 * a) };
    }
  }
  return best;
}

// how long at least one of the intervals [start, end) was open: the time something was being worked on
export function busyMs(intervals: readonly (readonly [number, number])[]): number {
  const sorted = [...intervals].sort((a, b) => a[0] - b[0]);
  let total = 0;
  let open: [number, number] | null = null;
  for (const [a, b] of sorted) {
    if (open && a <= open[1]) open[1] = Math.max(open[1], b);
    else {
      if (open) total += open[1] - open[0];
      open = [a, b];
    }
  }
  return open ? total + open[1] - open[0] : total;
}

export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? (s[m] ?? null) : ((s[m - 1] ?? 0) + (s[m] ?? 0)) / 2;
}

// the Rust postprocessing workers, used in turn
export const RUST_WORKERS = 2;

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
