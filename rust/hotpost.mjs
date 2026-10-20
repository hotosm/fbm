// Browser / Node entry point for the Rust -> wasm postprocessing (pkg/ from `wasm-pack build --release --target web --out-dir pkg -- --features wasm`).
//
//   import { loadPost } from "./hotpost.mjs";
//   const post = await loadPost(settings);            // settings.json object; optional 2nd arg: wasm URL / bytes
//   const { labels, polygons, instances_ms, polygons_ms } = post.process(maps);   // maps: Uint8Array of 4*512*512
//
// labels: Int32Array [512*512] (0 background, 1..N), identical to postprocess_vector.instance_map.
// polygons: GeoJSON-like FeatureCollection in pixel coordinates (x right, y down), one MultiPolygon per id (properties.id).
//   tolerance 0: the exact pixel-edge polygons of rasterio.features.shapes; > 0 (default 1): shared-edge aware VW simplification.
import init, { initSync, Post } from "./pkg/hotpost.js";

export async function loadPost(settings, wasm) {
  if (wasm instanceof ArrayBuffer || ArrayBuffer.isView(wasm)) initSync({ module: wasm });
  else await init(wasm === undefined ? undefined : { module_or_path: wasm });
  const p = new Post(settings.FOOTPRINT_INTERIOR, settings.FOOTPRINT_BORDER, settings.FLOW_STEPS, settings.FLOW_MIN_PX, settings.MIN_INSTANCE_AREA);
  const now = () => performance.now();
  return {
    instances: (maps, h = 512, w = 512) => p.instances(maps, h, w),
    polygons: (labels, tolerance = 1, h = 512, w = 512) => JSON.parse(p.polygons(labels, h, w, tolerance)),
    process(maps, tolerance = 1, h = 512, w = 512) {
      const t0 = now();
      const labels = p.instances(maps, h, w);
      const t1 = now();
      const polygons = JSON.parse(p.polygons(labels, h, w, tolerance));
      return { labels, polygons, instances_ms: t1 - t0, polygons_ms: now() - t1 };
    },
    free: () => p.free(),
  };
}
