import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `uv run golden-set serve` serves the API (and this app's build); in development the API calls go to it.
// GOLDEN_API=http://127.0.0.1:<port> when it runs on another port
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
  server: { proxy: { "/api": process.env.GOLDEN_API ?? "http://127.0.0.1:8788" } },
});
