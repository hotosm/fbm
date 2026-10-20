/// <reference lib="webworker" />
import postprocessVector from "../../../src/inference/postprocess_vector.py?raw";
import pipelineTile from "../../../src/pipeline/tile.py?raw";
import geo from "../../../src/predictions/geo.py?raw";
import regular from "../../../src/predictions/regular.py?raw";
import type { PyFull, PyInit, PyOutlines, PyReady, PyResult } from "./protocol";
import { serve } from "./rpc";
import webPost from "./web_post.py?raw";

// the repo's own Python postprocessing in Pyodide, with the sources copied in unchanged at build time. Started only when a configuration
// needs it: the first start downloads about 57 MB of packages from the CDN

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.7/full/";
const PACKAGES = ["numpy", "opencv-python", "shapely", "scipy", "rasterio"];
const HOME = "/home/pyodide/hot";
const FILES: Record<string, string> = {
  "pipeline/__init__.py": "",
  "pipeline/tile.py": pipelineTile,
  "inference/__init__.py": "",
  "inference/postprocess_vector.py": postprocessVector,
  "predictions/__init__.py": "",
  "predictions/geo.py": geo,
  "predictions/regular.py": regular,
  "web_post.py": webPost,
};

interface PyProxy {
  destroy?: () => void;
}
interface Pyodide {
  loadPackage: (names: string[]) => Promise<unknown>;
  runPython: (code: string) => unknown;
  pyimport: (name: string) => Record<string, (...args: unknown[]) => unknown> & PyProxy;
  FS: { mkdirTree: (p: string) => void; writeFile: (p: string, data: string) => void };
}

let module: (Record<string, (...args: unknown[]) => unknown> & PyProxy) | null = null;
const now = (): number => performance.now();

async function init(m: PyInit): Promise<PyReady> {
  let t = now();
  const { loadPyodide } = (await import(/* @vite-ignore */ `${PYODIDE}pyodide.mjs`)) as {
    loadPyodide: (o: { indexURL: string }) => Promise<Pyodide>;
  };
  const py = await loadPyodide({ indexURL: PYODIDE });
  const bootMs = now() - t;
  t = now();
  await py.loadPackage(PACKAGES);
  const packagesMs = now() - t;
  t = now();
  for (const [path, text] of Object.entries(FILES)) {
    const full = `${HOME}/${path}`;
    py.FS.mkdirTree(full.slice(0, full.lastIndexOf("/")));
    py.FS.writeFile(full, text);
  }
  py.runPython(`import sys; sys.path.insert(0, "${HOME}")`);
  module = py.pyimport("web_post");
  module.configure?.(JSON.stringify(m.settings));
  return { bootMs, packagesMs, importMs: now() - t };
}

function call(name: string, ...args: unknown[]): PyResult {
  const fn = module?.[name];
  if (!fn) throw new Error("Pyodide is not ready");
  return JSON.parse(fn(...args) as string) as PyResult;
}

serve<PyInit | PyFull | PyOutlines>(async (m) => {
  switch (m.type) {
    case "init":
      return { value: await init(m) };
    case "full":
      return { value: call("full", m.maps, m.x, m.y, m.regularise) };
    case "outlines":
      return { value: call("outlines", m.labels, m.interior, m.x, m.y) };
  }
});
