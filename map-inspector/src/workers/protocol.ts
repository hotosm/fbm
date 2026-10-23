import type { Feature } from "geojson";

import type { Runtime, Variant } from "@/core/inference";

// the messages between the inference engine and its workers. Every request carries an id and is answered once, with the same id

export type Reply<T> =
  | { readonly id: number; readonly ok: true; readonly value: T }
  | { readonly id: number; readonly ok: false; readonly error: string };

// model.worker: one ONNX session per worker (ORT's thread count is fixed once its wasm has started)
export interface ModelInit {
  readonly type: "init";
  readonly ortBase: string; // absolute URL of the folder with ort.*.min.mjs and its .wasm.gz files
  readonly modelUrl: string;
  readonly variant: Variant;
  readonly runtime: Runtime;
  readonly threads: number;
}
export interface ModelReady {
  readonly modelMb: number;
  readonly wasmMs: number; // fetching and unpacking ORT's wasm
  readonly downloadMs: number;
  readonly sessionMs: number;
  readonly threads: number;
  readonly isolated: boolean;
  readonly gpu: string | null;
}
export interface ModelRun {
  readonly type: "run";
  readonly template: string; // the imagery's z19 tile URL template ({z}/{x}/{y})
  // the 256 px window's top-left in z19 pixels (tile x * 256 + px); it is cut from the up to 4 tiles under it
  readonly ox: number;
  readonly oy: number;
}
// `maps` is uint8 [4, 512, 512] (interior, perimeter, vx, vy) over the window; null when the imagery has nothing there (404, or fully
// transparent)
export interface ModelResult {
  readonly maps: Uint8Array | null;
  readonly fetchMs: number;
  readonly modelMs: number;
}

// rust.worker: the hotpost crate
export interface RustInit {
  readonly type: "init";
}
export interface RustRun {
  readonly type: "run";
  readonly maps: Uint8Array;
  // the model's postprocessing settings (FOOTPRINT_INTERIOR, ...); a change makes a new Post
  readonly settings: Readonly<Record<string, number>>;
  // the window's top-left in z19 pixels, and the cell whose buildings (by centre) are kept, in fractional z19 tiles [x0, y0, x1, y1)
  readonly ox: number;
  readonly oy: number;
  readonly cell: readonly [number, number, number, number];
  // regular: Post.vectorise, instances and regular outlines in one call; polygons: instances, then their exact pixel-edge polygons
  readonly mode: "regular" | "polygons";
}
// for "regular" the one call's time is polygonsMs, and instancesMs is 0
export interface RustResult {
  readonly instancesMs: number;
  readonly polygonsMs: number;
  readonly features: Feature[];
}
