// Browser POC: ONNX model (onnxruntime-web, WASM or WebGPU) and/or the repo's Python postprocessing in Pyodide, on the benchmark chips.
// Query: model=fp32|fp16|int8|int8conv|none  ep=wasm|webgpu  post=pyodide|none  maps=model|ref  n=400  tag=name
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
  const meta = await (await fetch("/data/meta.json")).json();
  const settings = await (await fetch("/settings.json")).text();
  let session, ort, py;
  if (q.model && q.model !== "none") {
    ort = await import(q.ep === "webgpu" ? "/ort/ort.webgpu.min.mjs" : "/ort/ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = +(q.threads || navigator.hardwareConcurrency);
    if (q.ep === "webgpu") {
      const a = await navigator.gpu?.requestAdapter();
      result.gpu = a ? (a.info ? { vendor: a.info.vendor, architecture: a.info.architecture, description: a.info.description } : "adapter") : "none";
    }
    let t = now();
    const buf = await (await fetch(`/models/model_${q.model}.onnx`)).arrayBuffer();
    result.model_mb = buf.byteLength / 1e6; result.model_fetch_ms = now() - t; t = now();
    session = await ort.InferenceSession.create(buf, { executionProviders: [q.ep || "wasm"], graphOptimizationLevel: "all" });
    result.session_create_ms = now() - t;
    log(`session ${q.model} on ${q.ep}: ${result.model_mb.toFixed(1)} MB, create ${result.session_create_ms.toFixed(0)} ms, threads ${ort.env.wasm.numThreads}, isolated ${crossOriginIsolated}`);
  }
  if (q.post === "pyodide") {
    let t = now();
    const { loadPyodide } = await import("/pyodide/pyodide.mjs");
    py = await loadPyodide({ indexURL: location.origin + "/pyodide/", packageBaseUrl: location.origin + "/pycdn/" });
    result.pyodide_boot_ms = now() - t; t = now();
    await py.loadPackage(["numpy", "opencv-python", "shapely", "scipy", "rasterio"]);
    result.pyodide_packages_ms = now() - t;
    for (const f of ["postprocess_vector.py", "regular.py", "post.py"]) py.FS.writeFile(f, await (await fetch(`/py/${f}`)).text());
    t = now();
    py.runPython("import sys; sys.path.insert(0, '.'); import post");
    result.pyodide_import_ms = now() - t;
    log(`pyodide boot ${result.pyodide_boot_ms.toFixed(0)} ms, packages ${result.pyodide_packages_ms.toFixed(0)} ms, import ${result.pyodide_import_ms.toFixed(0)} ms`);
  }
  const process = py && py.globals.get("post") ? py.pyimport("post").process : null;
  for (let i = 0; i < N; i++) {
    const r = { i };
    let maps;
    if (session) {
      const { rgb, h, w } = await pixels(i);
      let t = now();
      const out = await session.run({ image: new ort.Tensor("uint8", rgb, [1, h, w, 3]) });
      maps = out.maps.data instanceof Uint8Array ? out.maps.data : new Uint8Array(await out.maps.getData());
      r.model_ms = now() - t;
      if (q.save !== "0") await put(`maps/${i}.bin`, maps);
    } else if (process) {
      maps = new Uint8Array(await (await fetch(`/refmaps/${i}`)).arrayBuffer());
    }
    if (process) {
      const [x, y] = meta[i].tile_id.split("-").slice(1, 3).map(Number);
      let t = now();
      const res = process(maps, settings, x, y);
      const [js, lab] = res.toJs();
      r.post_ms = now() - t;
      const o = JSON.parse(js); res.destroy();
      r.instances_ms = o.instances_ms; r.polygons_ms = o.polygons_ms; r.n = o.n;
      await put(`post/${i}.json`, JSON.stringify({ wkb: o.wkb }));
      if (i < 3) await put(`geojson/${i}.geojson`, o.geojson);
      await put(`labels/${i}.bin`, lab);
    }
    result.chips.push(r);
    if (i % 25 === 0) log(`chip ${i}: ${JSON.stringify(r)}`);
  }
  await put("summary.json", JSON.stringify(result));
  log("DONE");
  window.__done = true;
}
main().catch(e => { log("ERROR " + (e.stack || e)); window.__error = String(e.stack || e); window.__done = true; });
