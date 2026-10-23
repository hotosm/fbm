/// <reference lib="webworker" />
import type { Feature, FeatureCollection } from "geojson";

import { featureCentre, featuresToLonLat, GRID, shiftFeatures } from "@/core/inference";
import { TILE_PX, ZOOM } from "@/core/tile";

import init, { Post } from "../../../rust/pkg/hotpost.js";
import wasmUrl from "../../../rust/pkg/hotpost_bg.wasm?url";
import type { RustInit, RustResult, RustRun } from "./protocol";
import { serve } from "./rpc";

// the Rust -> wasm postprocessing (the repo's rust/, crate hotpost): instance ids bit-identical to postprocess_vector.instance_map, then
// either the server's regular outlines in lon/lat (Post.vectorise, the same as the pipeline's polygons.parquet), or polygons traced
// exactly on the pixel edges (= rasterio.features.shapes). The maps are of a 256 px window that need not be a tile: the buildings are placed
// at its offset, and only those whose centre is in the job's cell are kept

// the buildings whose centre is in cell [x0, y0, x1, y1) (fractional z19 tiles)
function inCell(features: Feature[], [x0, y0, x1, y1]: readonly [number, number, number, number]): Feature[] {
  return features.filter((f) => {
    const c = featureCentre(f);
    return c !== null && c.x >= x0 && c.x < x1 && c.y >= y0 && c.y < y1;
  });
}

let ready = false;
let cached: Post | null = null;
let cachedKey = "";

// the Post for these settings, made again when they change (switching models)
function postFor(s: Readonly<Record<string, number>>): Post {
  const key = JSON.stringify(s);
  if (!cached || key !== cachedKey) {
    cached?.free();
    cached = new Post(
      s.FOOTPRINT_INTERIOR ?? 0,
      s.FOOTPRINT_BORDER ?? 0,
      s.FLOW_STEPS ?? 0,
      s.FLOW_MIN_PX ?? 0,
      s.MIN_INSTANCE_AREA ?? 0,
    );
    cachedKey = key;
  }
  return cached;
}
const now = (): number => performance.now();

// the mean interior probability inside each instance, as geo.vectorise scores them
function scores(labels: Int32Array, maps: Uint8Array): Map<number, number> {
  const sums = new Map<number, [number, number]>();
  for (let i = 0; i < labels.length; i++) {
    const k = labels[i] ?? 0;
    if (k === 0) continue;
    const s = sums.get(k) ?? [0, 0];
    s[0] += (maps[i] ?? 0) / 255;
    s[1] += 1;
    sums.set(k, s);
  }
  return new Map([...sums].map(([k, [s, n]]) => [k, Math.round((s / n) * 1000) / 1000]));
}

serve<RustInit | RustRun>(async (m) => {
  if (m.type === "init") {
    const t = now();
    await init({ module_or_path: wasmUrl });
    ready = true;
    return { value: { initMs: now() - t } };
  }
  if (!ready) throw new Error("not initialised");
  const post = postFor(m.settings);
  let t = now();
  if (m.mode === "regular") {
    // one call: instances, regular outlines, scores and lon/lat, so its whole time counts as polygonsMs
    // Post.vectorise places the maps on a whole tile: the one the window starts in, then moved by the rest of the offset
    const tx = Math.floor(m.ox / TILE_PX);
    const ty = Math.floor(m.oy / TILE_PX);
    const fc = JSON.parse(post.vectorise(m.maps, GRID, GRID, tx, ty, ZOOM, true)) as FeatureCollection;
    const dx = m.ox / TILE_PX - tx;
    const dy = m.oy / TILE_PX - ty;
    const placed = dx || dy ? shiftFeatures(fc.features, dx, dy) : fc.features;
    const r: RustResult = { instancesMs: 0, polygonsMs: now() - t, features: inCell(placed, m.cell) };
    return { value: r };
  }
  const labels = post.instances(m.maps, GRID, GRID);
  const instancesMs = now() - t;
  t = now();
  const fc = JSON.parse(post.polygons(labels, GRID, GRID, 0)) as FeatureCollection;
  const polygonsMs = now() - t;
  const score = scores(labels, m.maps);
  const placed = featuresToLonLat(fc, m.ox / TILE_PX, m.oy / TILE_PX);
  const features: Feature[] = inCell(placed, m.cell).map((f) => {
    const id = (f.properties as { id?: number } | null)?.id ?? 0;
    return { ...f, properties: { id, score: score.get(id) ?? null } };
  });
  const r: RustResult = { instancesMs, polygonsMs, features };
  return { value: r };
});
