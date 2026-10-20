// Serves the benchmark page (cross-origin isolated, so WASM threads work) and drives it in Playwright Chromium, on the VHR benchmark chips
// that reference.py wrote to DATA (default outputs/browser_poc/data, gitignored; HOT_WEB_DATA overrides). Results go to DATA/browser/TAG.
//   node bench/run.mjs "model=fp32&ep=wasm&n=400&tag=wasm-fp32" [--headed] [--firefox]   (from map-inspector/, after pnpm install)
// --firefox drives the installed Firefox (FIREFOX, default the macOS app) with puppeteer-core, always headed: Playwright's own Firefox
// build has no WebGPU, and headless Firefox gets no GPU adapter
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const HERE = path.dirname(new URL(import.meta.url).pathname), APP = path.resolve(HERE, ".."), ROOT = path.resolve(APP, "..");
const DATA = path.resolve(process.env.HOT_WEB_DATA ?? path.join(ROOT, "outputs/browser_poc/data"));
const routes = [
  ["/ort/", path.join(APP, "node_modules/onnxruntime-web/dist")],
  ["/models/", path.join(APP, "public/models")],
  ["/data/", DATA],
];
const files = { "/": path.join(HERE, "index.html"), "/poc.js": path.join(HERE, "poc.js") };
const types = { ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".json": "application/json" };

const server = http.createServer(async (req, res) => {
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
  res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  const url = decodeURIComponent(req.url.split("?")[0]);
  try {
    if (req.method === "POST" && url.startsWith("/out/")) {
      const f = path.join(DATA, "browser", url.slice(5));
      fs.mkdirSync(path.dirname(f), { recursive: true });
      const chunks = []; for await (const c of req) chunks.push(c);
      fs.writeFileSync(f, Buffer.concat(chunks)); return res.end("ok");
    }
    let f = files[url];
    if (!f) for (const [p, d] of routes) if (url.startsWith(p)) f = path.join(d, url.slice(p.length));
    if (!f || !fs.existsSync(f)) { res.statusCode = 404; return res.end(); }
    res.setHeader("Content-Type", types[path.extname(f)] || "application/octet-stream");
    fs.createReadStream(f).pipe(res);
  } catch (e) { res.statusCode = 500; res.end(String(e)); }
});
await new Promise(r => server.listen(8765, r));

const query = process.argv[2] || "", headed = process.argv.includes("--headed");
const tag = new URLSearchParams(query).get("tag") || "run";
const firefox = process.argv.includes("--firefox");
let browser, page;
if (firefox) {
  const puppeteer = (await import("puppeteer-core")).default;
  browser = await puppeteer.launch({ browser: "firefox", headless: false, executablePath: process.env.FIREFOX ?? "/Applications/Firefox.app/Contents/MacOS/firefox",
    extraPrefsFirefox: { "dom.webgpu.enabled": true, "gfx.webgpu.ignore-blocklist": true } });
  page = await browser.newPage();
} else {
  browser = await chromium.launch({ channel: "chromium", headless: !headed, args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--ignore-gpu-blocklist"] });
  page = await browser.newPage();
}
page.on("console", m => console.log(`[page] ${m.text()}`));
page.on("pageerror", e => console.log(`[pageerror] ${e}`));
const t0 = Date.now();
await page.goto(`http://localhost:8765/?${query}`);
// Playwright takes (fn, arg, options), puppeteer (fn, options)
if (firefox) await page.waitForFunction(() => window.__done, { timeout: 0, polling: 1000 });
else await page.waitForFunction(() => window.__done, null, { timeout: 0, polling: 1000 });
const err = await page.evaluate(() => window.__error);
fs.mkdirSync(path.join(DATA, "browser", tag), { recursive: true });
fs.writeFileSync(path.join(DATA, "browser", tag, "server.json"), JSON.stringify({ wall_s: (Date.now() - t0) / 1000, error: err || null }, null, 1));
console.log(`wall ${(Date.now() - t0) / 1000}s${err ? ", ERROR" : ""}`);
await browser.close(); server.close();
