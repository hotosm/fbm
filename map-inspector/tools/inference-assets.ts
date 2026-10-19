import { createReadStream, existsSync, readFileSync, statSync } from "node:fs";
import { type ServerResponse } from "node:http";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { type Connect, type Plugin } from "vite";

// what the Inference mode loads besides the app, served by `vite dev` and `vite preview`:
//  <base>ort/     onnxruntime-web, loaded by the model worker as plain files instead of being bundled: its threaded wasm starts its own
//                 workers from its script's URL, which a bundled copy would not be. Also copied into the build. WebGPU uses the asyncify
//                 build (27 MB of wasm), WASM the plain one (14 MB)
//  <base>models/  the exported ONNX models (model_<variant>.onnx) from the gitignored public/models/ folder (scripts/export_web_onnx.py writes
//                 them). Not copied into the build: they are 25-100 MB each; a deployed copy points VITE_INFERENCE_MODELS at them
const ORT = [
  "ort.webgpu.min.mjs",
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
];
const MODEL = /^model_[a-z0-9]+\.onnx$/;

// `headers` are the page's cross-origin isolation headers: ORT's thread workers are started from these files, and a worker script without
// them is blocked on an isolated page
export function inferenceAssets(modelsDir: string, headers: Readonly<Record<string, string>>): Plugin {
  const app = join(dirname(fileURLToPath(import.meta.url)), "..");
  const dist = join(app, "node_modules/onnxruntime-web/dist");
  const models = resolve(app, modelsDir);
  // a HEAD request (the mode checks which models exist that way) gets the headers only, without reading the file
  const send = (head: boolean, res: ServerResponse, file: string, type: string): void => {
    res.setHeader("Content-Type", type);
    res.setHeader("Content-Length", String(statSync(file).size));
    res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
    for (const [k, v] of Object.entries(headers)) res.setHeader(k, v);
    if (head) res.end();
    else createReadStream(file).pipe(res);
  };
  const mount = (server: { middlewares: Connect.Server }): void => {
    server.middlewares.use((req, res, next) => {
      const path = req.url?.split("?")[0] ?? "";
      const head = req.method === "HEAD";
      const [, dir, name] = /\/(ort|models)\/([^/]+)$/.exec(path) ?? [];
      if (dir === "ort" && name && ORT.includes(name)) {
        send(head, res, join(dist, name), name.endsWith(".wasm") ? "application/wasm" : "text/javascript");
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
      for (const name of ORT)
        this.emitFile({ type: "asset", fileName: `ort/${name}`, source: readFileSync(join(dist, name)) });
    },
  };
}
