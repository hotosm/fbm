/// <reference lib="webworker" />
import type * as Ort from "onnxruntime-web";

import { TILE_PX } from "@/core/tile";
import { tileUrlOf } from "@/sources/oamCatalog";

import type { ModelInit, ModelReady, ModelResult, ModelRun } from "./protocol";
import { serve } from "./rpc";

// fetches z19 imagery tiles and runs the ONNX model on them (onnxruntime-web, WebGPU or WASM). Fetches overlap; session runs go one at a
// time, in the order asked for. ORT is loaded from the app's /ort/ folder (tools/inference-assets.ts), not bundled: its threaded wasm starts
// workers from its own script URL, which must be the plain file. Its wasm comes gzipped (.wasm.gz) and is unpacked here. With a stride
// under 256 the windows straddle tiles, and each tile is used by several windows, so the decoded tiles are kept (the last TILE_CACHE)

let ort: typeof Ort | null = null;
let session: Ort.InferenceSession | null = null;
let queue: Promise<unknown> = Promise.resolve();
const now = (): number => performance.now();
const TILE_CACHE = 256;
const tiles = new Map<string, Promise<ImageBitmap | null>>();

// ORT's wasm binary from <ortBase><name>.gz. A host may already have decoded it (Content-Encoding: gzip), so unpack only gzip bytes
async function ortWasm(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`onnxruntime wasm: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  const head = new Uint8Array(buf, 0, 2);
  if (head[0] !== 0x1f || head[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

// one at a time, in call order, whether the previous one failed or not
function serial<T>(fn: () => Promise<T>): Promise<T> {
  const run = queue.then(fn, fn);
  queue = run.catch(() => undefined);
  return run;
}

async function init(m: ModelInit): Promise<ModelReady> {
  let gpu: string | null = null;
  if (m.runtime === "webgpu") {
    const adapter = "gpu" in navigator ? await navigator.gpu.requestAdapter() : null;
    if (!adapter) throw new Error("WebGPU is not available in this browser");
    gpu = `${adapter.info.vendor} ${adapter.info.architecture}`.trim() || "yes";
  }
  const lib = (await import(
    /* @vite-ignore */ `${m.ortBase}${m.runtime === "webgpu" ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"}`
  )) as typeof Ort;
  lib.env.wasm.wasmPaths = m.ortBase;
  lib.env.wasm.numThreads = m.threads;
  let t = now();
  const wasm = m.runtime === "webgpu" ? "ort-wasm-simd-threaded.asyncify.wasm" : "ort-wasm-simd-threaded.wasm";
  lib.env.wasm.wasmBinary = await ortWasm(`${m.ortBase}${wasm}.gz`);
  const wasmMs = now() - t;
  t = now();
  const r = await fetch(m.modelUrl);
  if (!r.ok) throw new Error(`model ${m.variant}: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  const downloadMs = now() - t;
  t = now();
  session = await lib.InferenceSession.create(buf, { executionProviders: [m.runtime], graphOptimizationLevel: "all" });
  ort = lib;
  return {
    modelMb: buf.byteLength / 1e6,
    wasmMs,
    downloadMs,
    sessionMs: now() - t,
    threads: lib.env.wasm.numThreads,
    isolated: self.crossOriginIsolated,
    gpu,
  };
}

// an imagery tile, or null where the imagery has none (404, 204)
function tile(url: string): Promise<ImageBitmap | null> {
  const hit = tiles.get(url);
  if (hit) {
    tiles.delete(url); // re-inserted: most recently used last
    tiles.set(url, hit);
    return hit;
  }
  const p = (async () => {
    const r = await fetch(url);
    if (r.status === 404 || r.status === 204) return null;
    if (!r.ok) throw new Error(`imagery: HTTP ${r.status}`);
    return createImageBitmap(await r.blob());
  })();
  tiles.set(url, p);
  p.catch(() => tiles.delete(url)); // a failed fetch is tried again next time
  while (tiles.size > TILE_CACHE) {
    const oldest = tiles.keys().next().value;
    if (oldest === undefined) break;
    tiles.delete(oldest);
  }
  return p;
}

// RGB bytes of the 256 px window at z19 pixel (ox, oy), or null where the imagery has nothing (no tile, or every pixel transparent)
async function pixels(
  template: string,
  ox: number,
  oy: number,
): Promise<{ rgb: Uint8Array; h: number; w: number } | null> {
  const n = TILE_PX;
  const under: { tx: number; ty: number }[] = [];
  for (let ty = Math.floor(oy / n); ty * n < oy + n; ty++)
    for (let tx = Math.floor(ox / n); tx * n < ox + n; tx++) under.push({ tx, ty });
  const bmps = await Promise.all(under.map(({ tx, ty }) => tile(tileUrlOf(template, tx, ty))));
  if (bmps.every((b) => b === null)) return null;
  const c = new OffscreenCanvas(n, n);
  const ctx = c.getContext("2d");
  if (!ctx) throw new Error("no 2d context");
  under.forEach(({ tx, ty }, i) => {
    const b = bmps[i];
    if (b) ctx.drawImage(b, tx * n - ox, ty * n - oy, n, n);
  });
  const rgba = ctx.getImageData(0, 0, n, n).data;
  const rgb = new Uint8Array(n * n * 3);
  let opaque = 0;
  for (let p = 0, o = 0; p < rgba.length; p += 4) {
    rgb[o++] = rgba[p] ?? 0;
    rgb[o++] = rgba[p + 1] ?? 0;
    rgb[o++] = rgba[p + 2] ?? 0;
    if (rgba[p + 3] !== 0) opaque++;
  }
  return opaque === 0 ? null : { rgb, h: n, w: n };
}

async function run(m: ModelRun): Promise<ModelResult> {
  const t = now();
  const px = await pixels(m.template, m.ox, m.oy);
  const fetchMs = now() - t;
  if (!px) return { maps: null, fetchMs, modelMs: 0 };
  return serial(async () => {
    if (!session || !ort) throw new Error("no session");
    const t0 = now();
    const out = await session.run({ image: new ort.Tensor("uint8", px.rgb, [1, px.h, px.w, 3]) });
    const tensor = out.maps;
    if (!tensor) throw new Error("model has no `maps` output");
    const data =
      tensor.data instanceof Uint8Array ? tensor.data : new Uint8Array((await tensor.getData()) as Uint8Array);
    const maps = new Uint8Array(data); // a copy we own, so it can be transferred
    tensor.dispose();
    return { maps, fetchMs, modelMs: now() - t0 };
  });
}

serve<ModelInit | ModelRun>(async (m) => {
  if (m.type === "init") return { value: await init(m) };
  const r = await run(m);
  return { value: r, transfer: r.maps ? [r.maps.buffer] : [] };
});
