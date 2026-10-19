// The wasm (pkg/, wasm-pack --target web) in Node over maps/torch.npy.
//   node run_node.mjs MAPS.npy TOL stream|time [N] [PKG_DIR]   same output as the native bench (src/bin/bench.rs)
import { readFileSync, openSync, readSync, writeSync } from "node:fs";
import { performance } from "node:perf_hooks";
const [path, tolS, mode, nS, pkgDir = "./pkg"] = process.argv.slice(2);
const pkgUrl = new URL(`${pkgDir}/hotpost.js`, import.meta.url);
const { initSync, Post } = await import(pkgUrl);
let t = performance.now();
initSync({ module: readFileSync(new URL(`${pkgDir}/hotpost_bg.wasm`, import.meta.url)) });
const settings = JSON.parse(readFileSync(new URL("./settings.json", import.meta.url)));
const post = new Post(settings.FOOTPRINT_INTERIOR, settings.FOOTPRINT_BORDER, settings.FLOW_STEPS, settings.FLOW_MIN_PX, settings.MIN_INSTANCE_AREA);
const initMs = performance.now() - t;
const fd = openSync(path, "r");
const head = Buffer.alloc(10); readSync(fd, head, 0, 10, 0);
const hl = head.readUInt16LE(8);
const hdr = Buffer.alloc(hl); readSync(fd, hdr, 0, hl, 10);
const shape = hdr.toString().match(/\(([^)]*)\)/)[1].split(",").map(s => s.trim()).filter(Boolean).map(Number);
const [N0, , H, W] = shape, N = Math.min(N0, +(nS || N0)), tol = +tolS, chip = 4 * H * W;
const maps = new Uint8Array(chip), ti = [], tp = [];
for (let i = 0; i < N; i++) {
  readSync(fd, maps, 0, chip, 10 + hl + i * chip);
  const t0 = performance.now();
  const lab = post.instances(maps, H, W);        // Int32Array
  const t1 = performance.now();
  const geojson = post.polygons(lab, H, W, tol); // string
  const t2 = performance.now();
  ti.push(t1 - t0); tp.push(t2 - t1);
  if (mode === "stream") {
    const js = Buffer.from(`{"i":${i},"instances_ms":${t1 - t0},"polygons_ms":${t2 - t1},"geojson":${geojson}}`);
    const len = Buffer.alloc(4); len.writeUInt32LE(js.length);
    for (const b of [len, js, Buffer.from(lab.buffer, lab.byteOffset, lab.byteLength)]) { let o = 0; while (o < b.length) o += writeSync(1, b, o); }
  }
}
if (mode !== "stream") {
  const med = v => { const s = [...v].sort((a, b) => a - b); return +s[s.length >> 1].toFixed(2); };
  console.log(JSON.stringify({ chips: N, init_ms: +initMs.toFixed(2), first_instances_ms: +ti[0].toFixed(1), first_polygons_ms: +tp[0].toFixed(1), instances_ms_median: med(ti), polygons_ms_median: med(tp) }));
}
