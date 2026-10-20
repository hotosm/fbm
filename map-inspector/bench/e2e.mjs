// Drives the Inference mode of a running dev server (pnpm dev) in Playwright Chromium (WebGPU on) and checks the scheduling:
// at most N tiles in flight, layers appearing, timings recorded, and queued tiles dropped when the map pans. Screenshots and the
// timing JSON go to OUT (default ../outputs/web_inference, gitignored).
//   [ANYWHERE=lat,lon] node bench/e2e.mjs [http://localhost:5173] [--headed] [--pyodide] [--wasm]
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const args = process.argv.slice(2);
const BASE = args.find((a) => a.startsWith("http")) ?? "http://localhost:5173";
const OUT = path.resolve(process.env.OUT ?? path.join(path.dirname(new URL(import.meta.url).pathname), "../../outputs/web_inference"));
fs.mkdirSync(OUT, { recursive: true });
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

const browser = await chromium.launch({
  channel: "chromium",
  headless: !args.includes("--headed"),
  args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, acceptDownloads: true });
const problems = [];
page.on("console", (m) => {
  if (m.type() === "error" || m.type() === "warning") problems.push(`[${m.type()}] ${m.text()}`);
});
page.on("pageerror", (e) => problems.push(`[pageerror] ${e}`));
const failed = [];
page.on("requestfailed", (r) => failed.push(`${r.failure()?.errorText} ${r.url().slice(0, 140)}`));
page.on("response", (r) => {
  if (r.status() >= 400 && r.status() !== 404) failed.push(`${r.status()} ${r.url().slice(0, 140)}`);
});

// 1. the normal view: a project opens on its own; then the same place in the Inference mode, zoomed in
await page.goto(BASE);
await page.waitForFunction(() => /p=\d+/.test(location.hash) && /c=/.test(location.hash) && !/,2\.00$/.test(location.hash), null, { timeout: 60000 });
await page.waitForTimeout(4000);
await page.screenshot({ path: path.join(OUT, "view-mode.png") });
log("view mode", await page.evaluate(() => ({ hash: location.hash, isolated: crossOriginIsolated })));
const hash = new URLSearchParams((await page.evaluate(() => location.hash)).slice(1));
const [lat, lon] = hash.get("c").split(",").map(Number);
const zoom = Number(process.env.ZOOM ?? 18.6);
// a fresh load, since the viewer reloads itself on a hash change, which would race a page.reload()
await page.goto("about:blank");
await page.goto(`${BASE}/#m=inference&p=${hash.get("p")}&c=${lat},${lon},${zoom}`);
await page.waitForFunction(() => window.__inference?.getState().available !== null, null, { timeout: 30000 });
const st = () => page.evaluate(() => {
  const s = window.__inference.getState();
  return { inFlight: s.inFlight, queued: s.queued, dropped: s.dropped, layers: s.layers.map((l) => [l.key, l.tiles, l.buildings]), records: s.records.length, error: s.error, phase: s.phase, available: s.available, webgpu: s.webgpu, config: s.config, limit: s.limit, oneTime: s.oneTime };
});
log("ready", JSON.stringify(await st()));

// the most tiles ever in flight, watched from inside the page on every state change
await page.evaluate(() => {
  window.__maxInFlight = 0;
  window.__inference.subscribe((s) => (window.__maxInFlight = Math.max(window.__maxInFlight, s.inFlight)));
});
const setLimit = (n) => page.evaluate((n) => window.__inference.getState().setLimit(n), n);
const setConfig = (c) => page.evaluate((c) => window.__inference.getState().setConfig(c), c);
const waitTiles = async (n, timeout = 180000) => {
  const t0 = Date.now();
  for (;;) {
    const s = await st();
    const key = s.layers.find((l) => l[0].startsWith(cfgKey(s.config)));
    if (key && key[1] >= n) return s;
    if (Date.now() - t0 > timeout) throw new Error(`timeout waiting for ${n} tiles: ${JSON.stringify(s)}`);
    await page.waitForTimeout(500);
  }
};
const cfgKey = (c) => (c.runtime === "wasm" ? `${c.variant}/wasm/${c.threads}t` : `${c.variant}/webgpu`) + `/${c.post}/${c.regularise ? "regular" : "pixels"}`;

await setLimit(2);
const configs = [
  { variant: "fp16", runtime: "webgpu", post: "rust", regularise: true },
  { variant: "fp16", runtime: "webgpu", post: "rust", regularise: false },
];
if (args.includes("--pyodide")) configs.push({ variant: "fp16", runtime: "webgpu", post: "python", regularise: true });
if (args.includes("--wasm")) configs.push({ variant: "int8", runtime: "wasm", threads: 4, post: "rust", regularise: false });
for (const c of configs) {
  await setConfig(c);
  const s = await waitTiles(6);
  log("config", cfgKey(s.config), "max in flight", await page.evaluate(() => window.__maxInFlight), JSON.stringify(s.layers));
}

// 2. panning: the queue is replaced by the new view's tiles, so what was queued is dropped
await setConfig(configs[0]);
const before = await st();
const box = await page.locator("canvas.maplibregl-canvas").boundingBox();
await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
await page.mouse.down();
await page.mouse.move(box.x + box.width / 2 - 900, box.y + box.height / 2 - 300, { steps: 12 });
await page.mouse.up();
await page.waitForTimeout(1500);
const after = await st();
log("pan: queued", before.queued, "->", after.queued, "dropped", before.dropped, "->", after.dropped, "in flight", after.inFlight);
await waitTiles(before.layers.find((l) => l[0].startsWith(cfgKey(before.config)))[1] + 4);

// 3. zoomed out: nothing runs, a hint shows
await page.waitForTimeout(500);
await page.screenshot({ path: path.join(OUT, "inference-mode.png") });
const dl = page.waitForEvent("download");
await page.getByRole("button", { name: "Export timings (JSON)" }).click();
await (await dl).saveAs(path.join(OUT, "timings.json"));
await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
// wheel until the mode says the view is too far out (the URL's camera does not follow wheel zooms)
const status = () => page.getByTestId("inference-status").innerText();
for (let i = 0; i < 20 && !(await status()).includes("Zoom in"); i++) {
  await page.mouse.wheel(0, 600);
  await page.waitForTimeout(400);
}
await page.waitForTimeout(1500);
const out = await st();
const hint = await page.getByTestId("inference-status").innerText();
log("zoomed out:", hint.replace(/\s+/g, " "), "queued", out.queued);

const maxInFlight = await page.evaluate(() => window.__maxInFlight);

// 4. anywhere: a place outside the projects (ANYWHERE=lat,lon), on the finest OAM image the catalogue has there
let anywhere = null;
if (process.env.ANYWHERE) {
  const [alat, alon] = process.env.ANYWHERE.split(",").map(Number);
  await page.goto("about:blank");
  await page.goto(`${BASE}/#m=inference&p=${hash.get("p")}&c=${alat},${alon},18.6`);
  await page.waitForFunction(() => window.__inference?.getState().available !== null, null, { timeout: 30000 });
  await page.getByRole("button", { name: /Project imagery/ }).click();
  await page.getByRole("button", { name: "Find OAM images in view" }).click();
  const first = page.getByRole("list", { name: "OAM images in view" }).getByRole("button").first();
  await first.waitFor({ timeout: 30000 });
  const picked = (await first.innerText()).replace(/\s+/g, " ");
  await first.click();
  const t0 = Date.now();
  let s;
  do {
    await page.waitForTimeout(1000);
    s = await st();
  } while (!s.layers.some((l) => l[0].includes("|oam:") && l[1] >= 4) && Date.now() - t0 < 120000);
  await page.waitForTimeout(8000); // the basemap of a drone image at z19-20 comes slowly from titiler
  anywhere = { picked, layers: s.layers.filter((l) => l[0].includes("|oam:")), error: s.error };
  log("anywhere", JSON.stringify(anywhere));
  await page.screenshot({ path: path.join(OUT, "inference-anywhere.png") });
}

const summary = { maxInFlight, limit: 2, final: out, anywhere, problems: problems.slice(0, 40), failedRequests: failed.slice(0, 40) };
fs.writeFileSync(path.join(OUT, "e2e.json"), JSON.stringify(summary, null, 1));
log("max in flight", summary.maxInFlight, "problems", problems.length, "failed requests", failed.length);
for (const p of problems.slice(0, 15)) log(p.slice(0, 300));
for (const f of failed.slice(0, 15)) log(f);
await browser.close();
