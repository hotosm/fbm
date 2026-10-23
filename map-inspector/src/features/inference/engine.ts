import type { Feature, FeatureCollection } from "geojson";
import { type Map as MapLibre } from "maplibre-gl";

import {
  type Bounds,
  cellBox,
  configKey,
  configLabel,
  type InferenceConfig,
  type Job,
  modelFiles,
  modelKey,
  RUST_WORKERS,
  TileScheduler,
  VARIANTS,
  viewCells,
  windowOrigin,
} from "@/core/inference";
import { TILE_PX } from "@/core/tile";
import { type Imagery } from "@/sources/oamCatalog";
import type { ModelReady, ModelResult, RustResult } from "@/workers/protocol";
import { Rpc } from "@/workers/rpc";

import {
  currentImagery,
  type InferenceLayer,
  layerKeyOf,
  type OneTimeCost,
  PALETTE,
  type TileRecord,
  useInference,
} from "./store";

// runs the model and the postprocessing on the cells in view (z19 tiles at stride 256; see windowOrigin), a few at a time. Workers: the ONNX model (one per model
// configuration; a new one replaces it) and RUST_WORKERS for the Rust postprocessing

// where each model's ONNX exports are (core/inference.ts MODEL_FILES): `pnpm dev` loads them from public/models/<folder>/, a build from
// Hugging Face (the models with a hub folder only). VITE_INFERENCE_MODELS (a folder holding the <folder>/s) overrides either
const HF_MODELS = "https://huggingface.co/LundAISociety/dinov3-building-segmenter-by-dataset/resolve/main/";
const LOCAL_MODELS = import.meta.env.VITE_INFERENCE_MODELS ?? (import.meta.env.DEV ? "models/" : null);
// the folder of a configuration's model_<variant>.onnx; null when this build has no copy of that model
function modelsUrl(c: InferenceConfig): string | null {
  const m = modelFiles(c);
  if (LOCAL_MODELS !== null) return new URL(`${m.folder}/`, new URL(LOCAL_MODELS, document.baseURI)).href;
  return m.hub === null ? null : `${HF_MODELS}${m.hub}/`;
}
const ORT_URL = new URL("ort/", document.baseURI).href;
const now = (): number => performance.now();
const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

interface Model {
  readonly key: string;
  readonly rpc: Rpc;
  readonly ready: Promise<void>;
}

interface Snapshot {
  readonly config: InferenceConfig;
  readonly imagery: Imagery;
  readonly layer: string;
}

class Engine {
  private map: MapLibre | null = null;
  private active = false;
  private readonly scheduler = new TileScheduler(useInference.getState().limit);
  // layer key -> tile "x/y" -> features ([] for a tile with no imagery or no buildings)
  private readonly results = new Map<string, Map<string, Feature[]>>();
  private readonly failed = new Set<string>();
  private readonly snapshots = new Map<string, Snapshot>();
  private model: Model | null = null;
  private rust: { rpc: Rpc; ready: Promise<void> }[] | null = null;
  private nextRust = 0;

  constructor() {
    useInference.subscribe((s, prev) => {
      if (s.limit !== prev.limit) this.scheduler.limit = s.limit;
      if (this.probed && (s.config.encoder !== prev.config.encoder || s.config.decoder !== prev.config.decoder))
        void this.probeFiles();
      if (
        s.config !== prev.config ||
        s.limit !== prev.limit ||
        s.custom !== prev.custom ||
        s.projectImagery !== prev.projectImagery ||
        s.available !== prev.available
      )
        this.refresh();
    });
  }

  // whether this browser has WebGPU, then which files the model has
  private async probe(): Promise<void> {
    // the DOM types promise navigator.gpu, but browsers without WebGPU have none
    const webgpu = "gpu" in navigator ? (await navigator.gpu.requestAdapter().catch(() => null)) !== null : false;
    useInference.setState({ webgpu });
    if (!webgpu && useInference.getState().config.runtime === "webgpu")
      useInference.getState().setConfig({ runtime: "wasm" });
    await this.probeFiles();
  }

  private probing = 0;

  // which model_<variant>.onnx the current encoder x decoder has; a variant it lacks is replaced by one it has
  private async probeFiles(): Promise<void> {
    const token = ++this.probing;
    const config = useInference.getState().config;
    const url = modelsUrl(config);
    useInference.setState({ available: null, sizes: {} });
    const found = await Promise.all(
      VARIANTS.map(async (v) => {
        if (url === null) return null;
        const r = await fetch(`${url}model_${v}.onnx`, { method: "HEAD" }).catch(() => null);
        // a dev server answers unknown paths with the app's index.html
        if (!r?.ok || (r.headers.get("content-type") ?? "").includes("text/html")) return null;
        // Hugging Face gives an LFS file's size as x-linked-size
        const size = Number(r.headers.get("x-linked-size") ?? r.headers.get("content-length"));
        return { v, mb: size > 0 ? size / 1e6 : null };
      }),
    );
    if (token !== this.probing) return;
    const present = found.filter((f) => f !== null);
    const available = present.map((f) => f.v);
    const sizes = Object.fromEntries(present.flatMap((f) => (f.mb === null ? [] : [[f.v, f.mb]])));
    useInference.setState({ available, sizes });
    const { variant } = useInference.getState().config;
    if (!available.includes(variant) && available[0]) useInference.getState().setConfig({ variant: available[0] });
  }

  attach(map: MapLibre | null): void {
    this.map?.off("moveend", this.refresh);
    this.map = map;
    map?.on("moveend", this.refresh);
    this.refresh();
  }

  private probed = false;

  setActive(active: boolean): void {
    this.active = active;
    if (active && !this.probed) {
      this.probed = true;
      void this.probe();
    }
    this.refresh();
  }

  bounds(): Bounds | null {
    const b = this.map?.getBounds();
    return b ? { west: b.getWest(), south: b.getSouth(), east: b.getEast(), north: b.getNorth() } : null;
  }

  // the tiles of the view become the scheduler's wanted list; what left the view is dropped from the queue
  readonly refresh = (): void => {
    const s = useInference.getState();
    const imagery = currentImagery(s);
    const zoom = this.map?.getZoom() ?? 0;
    const zoomOk = zoom >= s.minZoom;
    const b = this.bounds();
    let jobs: Job[] = [];
    // what each job is to be run with; jobs that are no longer wanted or running are forgotten
    for (const k of [...this.snapshots.keys()]) if (!this.scheduler.isRunning(k)) this.snapshots.delete(k);
    if (this.active && b && zoomOk && imagery && s.available?.includes(s.config.variant)) {
      const layer = layerKeyOf(s.config, imagery.id);
      const snap: Snapshot = { config: s.config, imagery, layer };
      jobs = viewCells(b, s.config.stride).map((t) => {
        const key = `${layer}|${t.x}/${t.y}`;
        if (!this.snapshots.has(key)) this.snapshots.set(key, snap);
        return { ...t, key };
      });
    }
    this.scheduler.setWanted(jobs, (k) => this.isDone(k));
    useInference.setState({ zoomOk });
    this.pump();
  };

  private isDone(key: string): boolean {
    if (this.failed.has(key)) return true;
    const i = key.lastIndexOf("|");
    return this.results.get(key.slice(0, i))?.has(key.slice(i + 1)) ?? false;
  }

  private pump(): void {
    for (const job of this.scheduler.take()) void this.process(job);
    this.publish();
  }

  private publish(): void {
    const running = [...this.snapshots.keys()].filter((k) => this.scheduler.isRunning(k));
    const stride = (key: string): number => this.snapshots.get(key)?.config.stride ?? TILE_PX;
    useInference.setState({
      inFlight: this.scheduler.inFlight,
      queued: this.scheduler.queued,
      dropped: this.scheduler.dropped,
      jobs: [
        ...this.scheduler.queuedJobs.map((j) => ({ x: j.x, y: j.y, stride: stride(j.key), state: "queued" as const })),
        ...running.map((k) => {
          const [x, y] = (k.split("|").at(-1) ?? "0/0").split("/").map(Number);
          return { x: x ?? 0, y: y ?? 0, stride: stride(k), state: "running" as const };
        }),
      ],
    });
  }

  private async process(job: Job): Promise<void> {
    const snap = this.snapshots.get(job.key);
    const started = now();
    try {
      if (!snap) throw new Error("job without configuration");
      const { config, imagery } = snap;
      const model = this.ensureModel(config);
      await model.ready;
      const o = windowOrigin(job, config.stride);
      const m = await model.rpc.call<ModelResult>({ type: "run", template: imagery.template, ox: o.x, oy: o.y });
      let instancesMs = 0;
      let polygonsMs = 0;
      let features: Feature[] = [];
      if (m.maps) {
        const rust = await this.ensureRust();
        const mode = config.regularise ? "regular" : "polygons";
        const r = await rust.call<RustResult>(
          {
            type: "run",
            maps: m.maps,
            settings: modelFiles(config).settings,
            ox: o.x,
            oy: o.y,
            cell: cellBox(job, config.stride),
            mode,
          },
          [m.maps.buffer],
        );
        instancesMs = r.instancesMs;
        polygonsMs = r.polygonsMs;
        features = r.features;
      }
      this.store(snap, job, features, {
        layer: snap.layer,
        config: configKey(config),
        imagery: imagery.id,
        x: job.x,
        y: job.y,
        fetchMs: m.fetchMs,
        modelMs: m.modelMs,
        instancesMs,
        polygonsMs,
        totalMs: m.fetchMs + m.modelMs + instancesMs + polygonsMs,
        wallMs: now() - started,
        startMs: started,
        endMs: now(),
        buildings: features.length,
        empty: m.maps === null,
      });
      useInference.setState({ error: null });
    } catch (e) {
      // a replaced model worker cancels its jobs; they are simply not done, and run again when in view
      if (message(e) !== "cancelled") {
        this.failed.add(job.key);
        useInference.setState({ error: `tile ${job.x}/${job.y}: ${message(e)}` });
      }
    } finally {
      this.scheduler.finish(job.key);
      this.snapshots.delete(job.key);
      this.refresh();
    }
  }

  private store(snap: Snapshot, job: Job, features: Feature[], record: TileRecord): void {
    let tiles = this.results.get(snap.layer);
    if (!tiles) {
      tiles = new Map<string, Feature[]>();
      this.results.set(snap.layer, tiles);
    }
    tiles.set(`${job.x}/${job.y}`, features);
    const all = [...tiles.values()];
    useInference.setState((s) => {
      const existing = s.layers.find((l) => l.key === snap.layer);
      const counts = { tiles: tiles.size, buildings: all.reduce((a, f) => a + f.length, 0) };
      const layers: InferenceLayer[] = existing
        ? s.layers.map((l) => (l.key === snap.layer ? { ...l, ...counts, version: l.version + 1 } : l))
        : [
            ...s.layers,
            {
              key: snap.layer,
              config: snap.config,
              imagery: { id: snap.imagery.id, label: snap.imagery.label },
              color: PALETTE[s.layers.length % PALETTE.length] ?? "#ffffff",
              visible: true,
              version: 1,
              ...counts,
            },
          ];
      return { layers, records: [...s.records, record] };
    });
  }

  // every tile's features of a layer, as one collection
  collection(layer: string): FeatureCollection {
    const tiles = this.results.get(layer);
    return {
      type: "FeatureCollection",
      features: tiles
        ? [...tiles].flatMap(([tile, fs]) => fs.map((f) => ({ ...f, properties: { ...f.properties, tile } })))
        : [],
    };
  }

  private ensureModel(config: InferenceConfig): Model {
    const key = modelKey(config);
    if (this.model?.key === key) return this.model;
    this.model?.rpc.terminate();
    const rpc = new Rpc(new Worker(new URL("../../workers/model.worker.ts", import.meta.url), { type: "module" }));
    const label = configLabel(config).split(" · ").slice(0, 3).join(" · ");
    const ready = (async () => {
      useInference.setState({ phase: `Loading model ${label}…` });
      const t = now();
      try {
        const r = await rpc.call<ModelReady>({
          type: "init",
          ortBase: ORT_URL,
          modelUrl: `${modelsUrl(config) ?? ""}model_${config.variant}.onnx`,
          variant: config.variant,
          runtime: config.runtime,
          threads: config.threads,
        });
        this.oneTime({ what: `model ${key}`, ms: now() - t, detail: { ...r } });
      } finally {
        if (this.model?.key === key) useInference.setState({ phase: null });
      }
    })();
    // a model that failed to load stays failed (its tiles fail fast) until another configuration replaces it
    ready.catch((e: unknown) => {
      useInference.setState({ error: `model ${key}: ${message(e)}` });
    });
    this.model = { key, rpc, ready };
    return this.model;
  }

  // the Rust workers, used in turn, so the postprocessing of one tile doesn't wait for another's
  private async ensureRust(): Promise<Rpc> {
    this.rust ??= Array.from({ length: RUST_WORKERS }, (_, i) => {
      const rpc = new Rpc(new Worker(new URL("../../workers/rust.worker.ts", import.meta.url), { type: "module" }));
      const ready = (async () => {
        const t = now();
        const r = await rpc.call<{ initMs: number }>({ type: "init" });
        this.oneTime({ what: `rust ${i + 1}`, ms: now() - t, detail: { initMs: r.initMs } });
      })();
      return { rpc, ready };
    });
    const worker = this.rust[this.nextRust++ % this.rust.length];
    if (!worker) throw new Error("no rust worker");
    await worker.ready;
    return worker.rpc;
  }

  private oneTime(c: OneTimeCost): void {
    useInference.setState((s) => ({ oneTime: [...s.oneTime, c] }));
  }
}

export const engine = new Engine();

// for driving and checking the mode from a browser test; dev builds only
if (import.meta.env.DEV) Object.assign(window, { __inference: useInference });
