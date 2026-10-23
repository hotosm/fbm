import { create } from "zustand";

import { configKey, type InferenceConfig, type Variant } from "@/core/inference";
import { type Imagery } from "@/sources/oamCatalog";

// what the Inference mode shows: the options, the layers results were made for, the timings. The results themselves (GeoJSON per tile)
// live in the engine, outside React; a layer's `version` changes when its data does

export interface TileRecord {
  readonly layer: string; // layerKeyOf(config, imagery)
  readonly config: string;
  readonly imagery: string;
  readonly x: number;
  readonly y: number;
  readonly fetchMs: number;
  readonly modelMs: number;
  readonly instancesMs: number;
  readonly polygonsMs: number;
  // the four stages added up, and the time from the tile being handed out to its result (waiting for the model included)
  readonly totalMs: number;
  readonly wallMs: number;
  readonly startMs: number; // performance.now() when handed out and when done
  readonly endMs: number;
  readonly buildings: number;
  readonly empty: boolean; // the imagery had nothing there; not counted in the medians
}

export interface OneTimeCost {
  readonly what: string; // "model fp16/webgpu", "rust"
  readonly ms: number;
  readonly detail: Readonly<Record<string, number | string | boolean | null>>;
}

export interface InferenceLayer {
  readonly key: string; // configKey | imagery id
  readonly config: InferenceConfig;
  readonly imagery: Pick<Imagery, "id" | "label">;
  readonly color: string;
  readonly visible: boolean;
  readonly tiles: number;
  readonly buildings: number;
  readonly version: number;
}

export interface JobView {
  readonly x: number; // the cell, at `stride`
  readonly y: number;
  readonly stride: number;
  readonly state: "queued" | "running";
}

interface InferenceState {
  config: InferenceConfig;
  limit: number; // tiles in flight, 1-16
  minZoom: number;
  // the imagery picked by hand; null follows the selected project's OAM imagery
  custom: Imagery | null;
  projectImagery: Imagery | null;
  available: readonly Variant[] | null; // the current encoder x decoder's model files present; null while checking
  sizes: Partial<Record<Variant, number>>; // their sizes in MB, where the server says
  webgpu: boolean | null;
  zoomOk: boolean;
  inFlight: number;
  queued: number;
  dropped: number;
  jobs: readonly JobView[];
  phase: string | null; // what is loading (the model), if anything
  error: string | null;
  layers: readonly InferenceLayer[];
  records: readonly TileRecord[];
  oneTime: readonly OneTimeCost[];
  setConfig: (patch: Partial<InferenceConfig>) => void;
  setLimit: (n: number) => void;
  setCustom: (imagery: Imagery | null) => void;
  toggleLayer: (key: string) => void;
}

// distinct colours for the layers, in the order they are made
export const PALETTE = ["#f43f5e", "#22d3ee", "#facc15", "#a78bfa", "#4ade80", "#fb923c", "#f472b6", "#60a5fa"];

export const layerKeyOf = (config: InferenceConfig, imagery: string): string => `${configKey(config)}|${imagery}`;

const defaultThreads = (): number =>
  Math.max(1, Math.min(8, (globalThis.navigator as Navigator | undefined)?.hardwareConcurrency ?? 4));

export const useInference = create<InferenceState>((set) => ({
  config: {
    encoder: "dinov3",
    decoder: "vit320-lite",
    variant: "fp16",
    runtime: "webgpu",
    threads: defaultThreads(),
    regularise: true,
    stride: 192,
  }, // the server's polygons
  limit: 10,
  minZoom: 14,
  custom: null,
  projectImagery: null,
  available: null,
  sizes: {},
  webgpu: null,
  zoomOk: false,
  inFlight: 0,
  queued: 0,
  dropped: 0,
  jobs: [],
  phase: null,
  error: null,
  layers: [],
  records: [],
  oneTime: [],
  setConfig: (patch) => {
    set((s) => ({ config: { ...s.config, ...patch } }));
  },
  setLimit: (limit) => {
    set({ limit: Math.max(1, Math.min(16, limit)) });
  },
  setCustom: (custom) => {
    set({ custom });
  },
  toggleLayer: (key) => {
    set((s) => ({ layers: s.layers.map((l) => (l.key === key ? { ...l, visible: !l.visible } : l)) }));
  },
}));

export const currentImagery = (s: Pick<InferenceState, "custom" | "projectImagery">): Imagery | null =>
  s.custom ?? s.projectImagery;
