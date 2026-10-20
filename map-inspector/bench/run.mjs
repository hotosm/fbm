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
const CDN = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/";
const routes = [
  ["/ort/", path.join(APP, "node_modules/onnxruntime-web/dist")],
  ["/models/", path.join(APP, "public/models")],
  ["/data/", DATA],
];
const files = { "/py/postprocess_vector.py": path.join(ROOT, "src/inference/postprocess_vector.py"), "/py/regular.py": path.join(ROOT, "src/predictions/regular.py"),
  "/py/post.py": path.join(HERE, "post.py"), "/settings.json": path.join(ROOT, "rust/settings.json"), "/": path.join(HERE, "index.html"), "/poc.js": path.join(HERE, "poc.js") };
const types = { ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".html": "text/html", ".json": "application/json" };
let npyOffset;
const fetched = [];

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
    if (url.startsWith("/refmaps/")) {
      const fd = fs.openSync(path.join(DATA, "maps/torch.npy"), "r");
      if (npyOffset === undefined) { const h = Buffer.alloc(12); fs.readSync(fd, h, 0, 12, 0); npyOffset = 10 + h.readUInt16LE(8); }
      const n = 4 * 512 * 512, b = Buffer.alloc(n); fs.readSync(fd, b, 0, n, npyOffset + +url.slice(9) * n); fs.closeSync(fd);
      return res.end(b);
    }
    // Pyodide and its packages come from the CDN once, then from a local cache (DATA/pycache)
    if (url.startsWith("/pycdn/") || url.startsWith("/pyodide/")) {
      const name = url.slice(url.indexOf("/", 1) + 1), f = path.join(DATA, "pycache", name);
      if (!fs.existsSync(f)) {
        const r = await fetch(CDN + name); if (!r.ok) { res.statusCode = r.status; return res.end(); }
        fs.mkdirSync(path.dirname(f), { recursive: true }); fs.writeFileSync(f, Buffer.from(await r.arrayBuffer()));
      }
      fetched.push([name, fs.statSync(f).size]);
      return res.end(fs.readFileSync(f));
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
const pyBytes = fetched.reduce((s, [, n]) => s + n, 0);
fs.mkdirSync(path.join(DATA, "browser", tag), { recursive: true });
fs.writeFileSync(path.join(DATA, "browser", tag, "server.json"), JSON.stringify({ wall_s: (Date.now() - t0) / 1000, pyodide_bytes: pyBytes, pyodide_files: fetched, error: err || null }, null, 1));
console.log(`wall ${(Date.now() - t0) / 1000}s, pyodide download ${(pyBytes / 1e6).toFixed(1)} MB${err ? ", ERROR" : ""}`);
await browser.close(); server.close();
