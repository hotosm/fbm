import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// the build is a static Hugging Face Space (`pnpm run deploy`), served from wherever it is uploaded: relative asset paths.
// VITE_GOLDEN_REPO=<owner>/<name> reviews another dataset repo than LundAISociety/hot-golden-set
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
});
