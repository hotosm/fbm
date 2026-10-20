// Browser POC: the ONNX model (onnxruntime-web, WASM or WebGPU) on the benchmark chips; its maps are sent back for scoring
// (`compare.py maps` stacks them, then `reference.py score` runs the pipeline's postprocessing on them).
// Query: model=fp32|fp16|int8|int8conv  ep=wasm|webgpu  threads=N  n=400  save=0|1  tag=name
const q = Object.fromEntries(new URLSearchParams(location.search));
const N = +(q.n || 400), tag = q.tag || "run";
const logEl = document.getElementById("log");
const log = (...a) => { const s = a.join(" "); console.log(s); logEl.textContent += s + "\n"; };
const put = (path, body) => fetch(`/out/${tag}/${path}`, { method: "POST", body });
const now = () => performance.now();
const result = { query: q, crossOriginIsolated, cores: navigator.hardwareConcurrency, userAgent: navigator.userAgent, chips: [] };

async function pixels(i) {
  const bmp = await createImageBitmap(await (await fetch(`/data/chips/${String(i).padStart(3, "0")}.png`)).blob());
  const c = new OffscreenCanvas(bmp.width, bmp.height), ctx = c.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  const rgba = ctx.getImageData(0, 0, bmp.width, bmp.height).data, rgb = new Uint8Array(bmp.width * bmp.height * 3);
  for (let p = 0, o = 0; p < rgba.length; p += 4) { rgb[o++] = rgba[p]; rgb[o++] = rgba[p + 1]; rgb[o++] = rgba[p + 2]; }
  return { rgb, h: bmp.height, w: bmp.width };
}

async function main() {
  const ort = await import(q.ep === "webgpu" ? "/ort/ort.webgpu.min.mjs" : "/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = "/ort/";
  ort.env.wasm.numThreads = +(q.threads || navigator.hardwareConcurrency);
  if (q.ep === "webgpu") {
    const a = await navigator.gpu?.requestAdapter();
    result.gpu = a ? (a.info ? { vendor: a.info.vendor, architecture: a.info.architecture, description: a.info.description } : "adapter") : "none";
  }
  let t = now();
  const buf = await (await fetch(`/models/model_${q.model}.onnx`)).arrayBuffer();
  result.model_mb = buf.byteLength / 1e6; result.model_fetch_ms = now() - t; t = now();
  const session = await ort.InferenceSession.create(buf, { executionProviders: [q.ep || "wasm"], graphOptimizationLevel: "all" });
  result.session_create_ms = now() - t;
  log(`session ${q.model} on ${q.ep}: ${result.model_mb.toFixed(1)} MB, create ${result.session_create_ms.toFixed(0)} ms, threads ${ort.env.wasm.numThreads}, isolated ${crossOriginIsolated}`);
  for (let i = 0; i < N; i++) {
    const r = { i };
    const { rgb, h, w } = await pixels(i);
    const t = now();
    const out = await session.run({ image: new ort.Tensor("uint8", rgb, [1, h, w, 3]) });
    const maps = out.maps.data instanceof Uint8Array ? out.maps.data : new Uint8Array(await out.maps.getData());
    r.model_ms = now() - t;
    if (q.save !== "0") await put(`maps/${i}.bin`, maps);
    result.chips.push(r);
    if (i % 25 === 0) log(`chip ${i}: ${JSON.stringify(r)}`);
  }
  await put("summary.json", JSON.stringify(result));
  log("DONE");
  window.__done = true;
}
main().catch(e => { log("ERROR " + (e.stack || e)); window.__error = String(e.stack || e); window.__done = true; });
