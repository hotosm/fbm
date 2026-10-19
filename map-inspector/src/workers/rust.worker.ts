/// <reference lib="webworker" />
import type { Feature, FeatureCollection } from "geojson";

import { featuresToLonLat, GRID } from "@/core/inference";

import init, { Post } from "../../rust/pkg/hotpost.js";
import wasmUrl from "../../rust/pkg/hotpost_bg.wasm?url";
import type { RustInit, RustResult, RustRun } from "./protocol";
import { serve } from "./rpc";

// the Rust -> wasm postprocessing (rust/, crate hotpost): instance ids bit-identical to postprocess_vector.instance_map, then polygons
// traced on the pixel edges, either exact (= rasterio.features.shapes) or with a coverage-aware simplification (tolerance 1 px)

let post: Post | null = null;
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
    const s = m.settings;
    post = new Post(
      s.FOOTPRINT_INTERIOR ?? 0,
      s.FOOTPRINT_BORDER ?? 0,
      s.FLOW_STEPS ?? 0,
      s.FLOW_MIN_PX ?? 0,
      s.MIN_INSTANCE_AREA ?? 0,
    );
    return { value: { initMs: now() - t } };
  }
  if (!post) throw new Error("not initialised");
  let t = now();
  const labels = post.instances(m.maps, GRID, GRID);
  const instancesMs = now() - t;
  if (m.mode === "instances") {
    const r: RustResult = { instancesMs, polygonsMs: 0, features: null, labels };
    return { value: r, transfer: [labels.buffer] };
  }
  t = now();
  const fc = JSON.parse(post.polygons(labels, GRID, GRID, m.mode === "exact" ? 0 : 1)) as FeatureCollection;
  const polygonsMs = now() - t;
  const score = scores(labels, m.maps);
  const features: Feature[] = featuresToLonLat(fc, m.x, m.y).map((f) => {
    const id = (f.properties as { id?: number } | null)?.id ?? 0;
    return { ...f, properties: { id, score: score.get(id) ?? null } };
  });
  const r: RustResult = { instancesMs, polygonsMs, features, labels: null };
  return { value: r };
});
