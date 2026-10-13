// shift and fit in the browser, as the pipeline's align_shift and the golden set's server measured them: the labels and
// the model's buildings rasterised like rasterio does, and the IoU of every whole-pixel shift within max_shift_m

import { bbox, contains, type Pt, type Rings, translate } from "./geometry";
import { type Shift } from "./types";

export interface Consts {
  readonly size: number; // the tile's pixels across
  readonly max_shift_m: number;
  readonly min_shift_gain: number; // the tile's shift is kept only when it raises the IoU this much
  readonly fit_min_gain: number; // and a single label's fit this much
}

// a grid of w x h pixels whose top left pixel starts at (x0, y0) in tile pixels
interface Grid {
  readonly w: number;
  readonly h: number;
  readonly x0: number;
  readonly y0: number;
}

// 1 where the centre of a pixel is inside one of the polygons (even-odd over a polygon's rings), as rasterio burns them
// (not all_touched): rows take the centres in [y0, y1) of an edge, columns those in (xa, xb] between two crossings
export function rasterise(polygons: readonly Rings[], g: Grid): Uint8Array {
  const out = new Uint8Array(g.w * g.h);
  for (const rings of polygons) {
    const valid = rings.filter((r) => r.length >= 3);
    for (let r = 0; r < g.h; r++) {
      const y = g.y0 + r + 0.5;
      const xs: number[] = [];
      for (const ring of valid)
        for (let i = 0; i < ring.length; i++) {
          const [xa, ya] = ring[i] ?? [0, 0];
          const [xb, yb] = ring[(i + 1) % ring.length] ?? [0, 0];
          if (ya > y !== yb > y) xs.push(xa + ((y - ya) * (xb - xa)) / (yb - ya));
        }
      xs.sort((a, b) => a - b);
      for (let i = 0; i + 1 < xs.length; i += 2) {
        const c0 = Math.max(0, Math.floor((xs[i] ?? 0) - g.x0 + 0.5));
        const c1 = Math.min(g.w, Math.floor((xs[i + 1] ?? 0) - g.x0 + 0.5));
        out.fill(1, r * g.w + c0, Math.max(r * g.w + c0, r * g.w + c1));
      }
    }
  }
  return out;
}

const count = (m: Uint8Array): number => m.reduce((s, v) => s + v, 0);

// the model's mean probability (size x size, 0-1) over the pixels of the polygon on the tile, null when it has none there
export function signal(rings: Rings, prob: Float32Array, size: number): number | null {
  const m = rasterise([rings], { w: size, h: size, x0: 0, y0: 0 });
  let sum = 0,
    n = 0;
  for (let i = 0; i < m.length; i++)
    if (m[i]) {
      sum += prob[i] ?? 0;
      n++;
    }
  return n ? sum / n : null;
}

// the IoU of the predictions `pm` (w x h) with the labels `lm` (rasterised on that window padded by k) moved dx px right
// and dy px down, at [(dy + k) * (2k + 1) + dx + k] for every dy, dx in -k..k; NaN where neither has a building
export function iouSurface(lm: Uint8Array, pm: Uint8Array, w: number, h: number, k: number): Float64Array {
  const n = 2 * k + 1,
    pw = w + 2 * k;
  const overlap = new Float64Array(n * n);
  for (let R = 0; R < h + 2 * k; R++)
    for (let C = 0; C < pw; C++) {
      if (!lm[R * pw + C]) continue;
      // the label pixel lands on the window's (R - k + dy, C - k + dx)
      for (let dy = Math.max(-k, k - R); dy <= Math.min(k, h - 1 + k - R); dy++)
        for (let dx = Math.max(-k, k - C); dx <= Math.min(k, w - 1 + k - C); dx++)
          if (pm[(R - k + dy) * w + C - k + dx]) {
            const i = (dy + k) * n + dx + k;
            overlap[i] = (overlap[i] ?? 0) + 1;
          }
    }
  // the labels inside the window at each shift: a box sum of lm's rows k - dy.. and columns k - dx..
  const cum = new Float64Array((h + 2 * k + 1) * (pw + 1));
  const at = (R: number, C: number): number => cum[R * (pw + 1) + C] ?? 0;
  for (let R = 0; R < h + 2 * k; R++)
    for (let C = 0; C < pw; C++)
      cum[(R + 1) * (pw + 1) + C + 1] = (lm[R * pw + C] ?? 0) + at(R, C + 1) + at(R + 1, C) - at(R, C);
  const predicted = count(pm);
  const surf = new Float64Array(n * n);
  for (let dy = -k; dy <= k; dy++)
    for (let dx = -k; dx <= k; dx++) {
      const [r0, c0] = [k - dy, k - dx];
      const labels = at(r0 + h, c0 + w) - at(r0, c0 + w) - at(r0 + h, c0) + at(r0, c0);
      const i = (dy + k) * n + dx + k;
      const union = labels + predicted - (overlap[i] ?? 0);
      surf[i] = union > 0 ? (overlap[i] ?? 0) / union : NaN;
    }
  return surf;
}

// the first highest value, scanning dy then dx from -k as numpy's (nan)argmax does, as the shift [dx, dy]
function best(surf: Float64Array, k: number): [number, number] {
  let at = 0;
  for (let i = 1; i < surf.length; i++) if ((surf[i] ?? NaN) > (surf[at] ?? NaN) || isNaN(surf[at] ?? NaN)) at = i;
  const n = 2 * k + 1;
  return [(at % n) - k, Math.floor(at / n) - k];
}

// the max shift in pixels, using the smaller pixel size so the search covers at least max_shift_m both ways
const reach = ([mx, my]: readonly [number, number], c: Consts): number => Math.ceil(c.max_shift_m / Math.min(mx, my));

// the whole-pixel translation of all labels that best matches the model's buildings on the tile, kept only when it gains
// min_shift_gain; with the labels' signals where they end up
export function shift(
  labels: readonly Rings[],
  predicted: readonly Rings[],
  metresPerPx: readonly [number, number],
  c: Consts,
  prob: Float32Array,
): Shift {
  const k = reach(metresPerPx, c);
  const pm = rasterise(predicted, { w: c.size, h: c.size, x0: 0, y0: 0 });
  const lm = rasterise(labels, { w: c.size + 2 * k, h: c.size + 2 * k, x0: -k, y0: -k });
  const surf = iouSurface(lm, pm, c.size, c.size, k);
  const centre = (surf.length - 1) / 2;
  const before = surf[centre] ?? NaN;
  if (isNaN(before)) return { dx: 0, dy: 0, iou_before: null, iou_after: null };
  let [dx, dy] = best(surf, k);
  const after = surf[(dy + k) * (2 * k + 1) + dx + k] ?? NaN;
  if (after - before < c.min_shift_gain) [dx, dy] = [0, 0];
  return {
    dx,
    dy,
    iou_before: before,
    iou_after: dx === 0 && dy === 0 ? before : after,
    signals: labels.map((l) => signal(translate(l, dx, dy), prob, c.size)),
  };
}

function segmentDistance(a: Pt, b: Pt, p: Pt, q: Pt): number {
  const cross = (o: Pt, u: Pt, v: Pt): number => (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0]);
  const [d1, d2, d3, d4] = [cross(p, q, a), cross(p, q, b), cross(a, b, p), cross(a, b, q)];
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return 0;
  const toSegment = (o: Pt, u: Pt, v: Pt): number => {
    const [ex, ey] = [v[0] - u[0], v[1] - u[1]];
    const t = Math.max(0, Math.min(1, ((o[0] - u[0]) * ex + (o[1] - u[1]) * ey) / (ex * ex + ey * ey || 1)));
    return Math.hypot(o[0] - u[0] - t * ex, o[1] - u[1] - t * ey);
  };
  return Math.min(toSegment(a, p, q), toSegment(b, p, q), toSegment(p, a, b), toSegment(q, a, b));
}

// the distance between two polygons, as shapely measures it: 0 when they share a point
export function distance(a: Rings, b: Rings): number {
  const [pa, pb] = [a[0]?.[0], b[0]?.[0]];
  if (!pa || !pb || contains(b, pa) || contains(a, pb)) return pa && pb ? 0 : Infinity;
  const edges = (rings: Rings): [Pt, Pt][] =>
    rings.flatMap((r) => r.map((p, i): [Pt, Pt] => [p, r[(i + 1) % r.length] ?? p]));
  let d = Infinity;
  for (const [p, q] of edges(a)) for (const [u, v] of edges(b)) d = Math.min(d, segmentDistance(p, q, u, v));
  return d;
}

// the whole-pixel translation that best lines one label up with the predicted building it lies on most (the nearest
// when it lies on none) within max_shift_m, or none when it does not gain fit_min_gain
export function fit(
  label: Rings,
  predicted: readonly Rings[],
  metresPerPx: readonly [number, number],
  c: Consts,
): Shift {
  const none: Shift = { dx: 0, dy: 0, iou_before: null, iou_after: null };
  const k = reach(metresPerPx, c);
  const lb = bbox(label);
  if (!isFinite(lb.x0)) return none;
  // the overlap is counted in pixels, on the label's bounding box
  const [x0, y0] = [Math.floor(lb.x0), Math.floor(lb.y0)];
  const own = { x0, y0, w: Math.ceil(lb.x1) - x0, h: Math.ceil(lb.y1) - y0 };
  const lm0 = rasterise([label], own);
  let target: Rings | null = null,
    most = -1,
    nearest = Infinity;
  for (const p of predicted) {
    const d = distance(label, p);
    if (d > k) continue;
    const pm0 = rasterise([p], own);
    const shared = lm0.reduce((s, v, i) => s + (v & (pm0[i] ?? 0)), 0);
    if (shared > most || (shared === most && d < nearest)) [target, most, nearest] = [p, shared, d];
  }
  if (!target) return none;
  const tb = bbox(target);
  const col0 = Math.floor(Math.min(lb.x0, tb.x0)) - k,
    row0 = Math.floor(Math.min(lb.y0, tb.y0)) - k;
  const w = Math.ceil(Math.max(lb.x1, tb.x1)) + k - col0,
    h = Math.ceil(Math.max(lb.y1, tb.y1)) + k - row0;
  const pm = rasterise([target], { w, h, x0: col0, y0: row0 });
  const lm = rasterise([label], { w: w + 2 * k, h: h + 2 * k, x0: col0 - k, y0: row0 - k });
  const surf = iouSurface(lm, pm, w, h, k).map((v) => (isNaN(v) ? 0 : v));
  const [dx, dy] = best(surf, k);
  const before = surf[(surf.length - 1) / 2] ?? 0,
    after = surf[(dy + k) * (2 * k + 1) + dx + k] ?? 0;
  if (after - before < c.fit_min_gain) return { dx: 0, dy: 0, iou_before: before, iou_after: before };
  return { dx, dy, iou_before: before, iou_after: after };
}
