import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { loadEnv } from "vite";
import { defineConfig } from "vitest/config";

import { dataMount } from "./tools/data-mount";

// base is relative so the same build runs from a GitHub Pages sub-path, Vercel root or a local `vite preview`
export default defineConfig(({ mode }) => {
  // VIEWER_DATA may come from the shell or from .env.local, so a plain `pnpm dev` finds the models
  const dataDir = process.env.VIEWER_DATA ?? loadEnv(mode, process.cwd(), "").VIEWER_DATA;
  return {
    base: process.env.VIEWER_BASE ?? "./",
    // VIEWER_DATA=<folder> pnpm dev  mounts a folder of parquet predictions (and optionally a manifest.json) at /__data/
    plugins: [react(), tailwindcss(), dataMount(dataDir)],
    resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
    worker: { format: "es" },
    // `vite preview` refuses requests for hostnames it does not know; VIEWER_HOSTS=a.example.org,b.example.org names the public ones
    preview: { allowedHosts: (process.env.VIEWER_HOSTS ?? "").split(",").filter(Boolean) },
    // *.net.test.ts hit the network (HF); `pnpm test:net` runs them
    test: { exclude: process.env.NET_TESTS ? [] : ["**/node_modules/**", "**/*.net.test.ts"] },
  };
});
