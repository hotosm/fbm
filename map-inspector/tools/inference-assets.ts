import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { type ServerResponse } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

import { type Connect, type Plugin } from "vite";

// what the Inference mode loads besides the app, served by `vite dev` and `vite preview`:
//  <base>ort/     onnxruntime-web, loaded by the model worker as plain files instead of being bundled: its threaded wasm starts its own
//                 workers from its script's URL, which a bundled copy would not be. Also copied into the build. WebGPU uses the asyncify
//                 build (27 MB of wasm), WASM the plain one (14 MB). The wasm is served gzipped (ort/*.wasm.gz, 6.6 and 3.5 MB) and the model
//                 worker unpacks it: static hosts cap file size (Cloudflare Pages: 25 MiB), which the asyncify build is over
//  <base>models/  the exported ONNX models (model_<variant>.onnx) from the gitignored public/models/ folder (scripts/export_web_onnx.py writes
//                 them). Not copied into the build: they are 25-100 MB each; a build loads them from Hugging Face (see engine.ts)
// The build also gets a _headers file (Cloudflare Pages, Netlify) with the cross-origin isolation headers
const ORT = [
  "ort.webgpu.min.mjs",
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm.gz",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm.gz",
];
const MODEL = /^model_[a-z0-9]+\.onnx$/;

// `headers` are the page's cross-origin isolation headers: ORT's thread workers are started from these files, and a worker script without
// them is blocked on an isolated page
export function inferenceAssets(modelsDir: string, headers: Readonly<Record<string, string>>): Plugin {
  const app = join(dirname(fileURLToPath(import.meta.url)), "..");
  const dist = join(app, "node_modules/onnxruntime-web/dist");
  const models = resolve(app, modelsDir);
  // a HEAD request (the mode checks which models exist that way) gets the headers only, without reading the file
  // gzipped once per process: level 9 takes a few seconds for the 27 MB asyncify wasm
  const gzipped = new Map<string, Buffer>();
  const ortFile = (name: string): Buffer | string => {
    if (!name.endsWith(".gz")) return join(dist, name);
    let gz = gzipped.get(name);
    if (!gz) gzipped.set(name, (gz = gzipSync(readFileSync(join(dist, name.slice(0, -3))), { level: 9 })));
    return gz;
  };
  const send = (head: boolean, res: ServerResponse, file: Buffer | string, type: string): void => {
    res.setHeader("Content-Type", type);
    res.setHeader("Content-Length", String(typeof file === "string" ? statSync(file).size : file.byteLength));
    res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
    for (const [k, v] of Object.entries(headers)) res.setHeader(k, v);
    if (head) res.end();
    else if (typeof file === "string") createReadStream(file).pipe(res);
    else res.end(file);
  };
  const mount = (server: { middlewares: Connect.Server }): void => {
    server.middlewares.use((req, res, next) => {
      const path = req.url?.split("?")[0] ?? "";
      const head = req.method === "HEAD";
      const [, dir, name] = /\/(ort|models)\/([^/]+)$/.exec(path) ?? [];
      if (dir === "ort" && name && ORT.includes(name)) {
        send(head, res, ortFile(name), name.endsWith(".gz") ? "application/gzip" : "text/javascript");
        return;
      }
      if (dir === "models" && name && MODEL.test(name)) {
        const file = join(models, name);
        if (existsSync(file)) send(head, res, file, "application/octet-stream");
        else {
          res.statusCode = 404;
          res.end();
        }
        return;
      }
      next();
    });
  };
  return {
    name: "inference-assets",
    configureServer: mount,
    configurePreviewServer: mount,
    generateBundle() {
      for (const name of ORT) {
        const file = ortFile(name);
        this.emitFile({ type: "asset", fileName: `ort/${name}`, source: typeof file === "string" ? readFileSync(file) : file });
      }
      const lines = Object.entries(headers).map(([k, v]) => `  ${k}: ${v}`);
      this.emitFile({ type: "asset", fileName: "_headers", source: ["/*", ...lines, ""].join("\n") });
    },
  };
}
