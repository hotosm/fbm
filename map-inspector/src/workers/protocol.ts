import type { Feature } from "geojson";

import type { Runtime, Variant } from "@/core/inference";

// the messages between the inference engine and its workers. Every request carries an id and is answered once, with the same id

export type Reply<T> =
  | { readonly id: number; readonly ok: true; readonly value: T }
  | { readonly id: number; readonly ok: false; readonly error: string };

// model.worker: one ONNX session per worker (ORT's thread count is fixed once its wasm has started)
export interface ModelInit {
  readonly type: "init";
  readonly ortBase: string; // absolute URL of the folder with ort.*.min.mjs and its .wasm files
  readonly modelUrl: string;
  readonly variant: Variant;
  readonly runtime: Runtime;
  readonly threads: number;
}
export interface ModelReady {
  readonly modelMb: number;
  readonly downloadMs: number;
  readonly sessionMs: number;
  readonly threads: number;
  readonly isolated: boolean;
  readonly gpu: string | null;
}
export interface ModelRun {
  readonly type: "run";
  readonly url: string; // the z19 imagery tile
}
// `maps` is uint8 [4, 512, 512] (interior, perimeter, vx, vy); null when the imagery has nothing there (404, or fully transparent)
export interface ModelResult {
  readonly maps: Uint8Array | null;
  readonly fetchMs: number;
  readonly modelMs: number;
}

// rust.worker: the hotpost crate
export interface RustInit {
  readonly type: "init";
  readonly settings: Readonly<Record<string, number>>;
}
export interface RustRun {
  readonly type: "run";
  readonly maps: Uint8Array;
  readonly x: number;
  readonly y: number;
  // polygons: instances and their exact pixel-edge polygons (lon/lat); instances: only the label map, for Pyodide's regular outlines
  readonly mode: "polygons" | "instances";
}
export interface RustResult {
  readonly instancesMs: number;
  readonly polygonsMs: number;
  readonly features: Feature[] | null;
  readonly labels: Int32Array | null;
}

// pyodide.worker: the repo's Python
export interface PyInit {
  readonly type: "init";
  readonly settings: Readonly<Record<string, number>>;
}
export interface PyReady {
  readonly bootMs: number;
  readonly packagesMs: number;
  readonly importMs: number;
}
export interface PyFull {
  readonly type: "full";
  readonly maps: Uint8Array;
  readonly regularise: boolean;
  readonly x: number;
  readonly y: number;
}
export interface PyOutlines {
  readonly type: "outlines";
  readonly labels: Int32Array;
  readonly interior: Uint8Array;
  readonly x: number;
  readonly y: number;
}
export interface PyResult {
  readonly instancesMs?: number;
  readonly polygonsMs: number;
  readonly features: Feature[];
}
