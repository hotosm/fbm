import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";

import { dataMount } from "./tools/data-mount";
import { inferenceAssets } from "./tools/inference-assets";

// cross-origin isolation, which WASM threads (SharedArrayBuffer) need for the Inference mode. `credentialless` rather than `require-corp`:
// cross-origin requests without credentials still load when the server sends no Cross-Origin-Resource-Policy, so nothing else changes
const ISOLATION = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

// base is relative so the same build runs from a GitHub Pages sub-path, Vercel root or a local `vite preview`
export default defineConfig(({ mode }) => {
  // VIEWER_DATA may come from the shell or from .env.local, so a plain `pnpm dev` finds the models
  const dataDir = process.env.VIEWER_DATA ?? loadEnv(mode, process.cwd(), "").VIEWER_DATA;
  return {
    base: process.env.VIEWER_BASE ?? "./",
    // VIEWER_DATA=<folder> pnpm dev  mounts a folder of parquet predictions (and optionally a manifest.json) at /__data/
    plugins: [react(), tailwindcss(), dataMount(dataDir), inferenceAssets("public/models", ISOLATION)],
    resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
    worker: { format: "es" },
    // public/ holds only the gitignored ONNX models (public/models/, 25-100 MB each), which the build leaves out; see tools/inference-assets
    build: { copyPublicDir: false },
    // the Pyodide worker imports the repo's Python sources (../src) as text, unchanged; the Rust worker the wasm package (../rust/pkg)
    server: {
      headers: ISOLATION,
      fs: { allow: [".", "../src/inference", "../src/predictions", "../src/pipeline", "../rust"] },
    },
    // `vite preview` refuses requests for hostnames it does not know; VIEWER_HOSTS=a.example.org,b.example.org names the public ones
    preview: { headers: ISOLATION, allowedHosts: (process.env.VIEWER_HOSTS ?? "").split(",").filter(Boolean) },
    // *.net.test.ts hit the network (HF); `pnpm test:net` runs them
    test: { exclude: process.env.NET_TESTS ? [] : ["**/node_modules/**", "**/*.net.test.ts"] },
  };
});
