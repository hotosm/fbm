import type { Feature, FeatureCollection } from "geojson";
import { type Map as MapLibre } from "maplibre-gl";

import {
  type Bounds,
  configKey,
  configLabel,
  type InferenceConfig,
  type Job,
  modelKey,
  POST_SETTINGS,
  TileScheduler,
  type Variant,
  VARIANTS,
  viewTiles,
} from "@/core/inference";
import { type Imagery, tileUrlOf } from "@/sources/oamCatalog";
import type { ModelReady, ModelResult, PyReady, PyResult, RustResult } from "@/workers/protocol";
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

// runs the model and the postprocessing on the z19 tiles in view, a few at a time. Three workers: the ONNX model (one per model
// configuration; a new one replaces it), the Rust postprocessing, and Pyodide (only started when a configuration needs it)

const MODELS_URL = new URL(import.meta.env.VITE_INFERENCE_MODELS ?? "models/", document.baseURI).href;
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
  private readonly scheduler = new TileScheduler(3);
  // layer key -> tile "x/y" -> features ([] for a tile with no imagery or no buildings)
  private readonly results = new Map<string, Map<string, Feature[]>>();
  private readonly failed = new Set<string>();
  private readonly snapshots = new Map<string, Snapshot>();
  private model: Model | null = null;
  private rust: { rpc: Rpc; ready: Promise<void> } | null = null;
  private py: { rpc: Rpc; ready: Promise<void> } | null = null;

  constructor() {
    useInference.subscribe((s, prev) => {
      if (s.limit !== prev.limit) this.scheduler.limit = s.limit;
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

  // which model files exist, and whether this browser has WebGPU
  private async probe(): Promise<void> {
    // the DOM types promise navigator.gpu, but browsers without WebGPU have none
    const webgpu = "gpu" in navigator ? (await navigator.gpu.requestAdapter().catch(() => null)) !== null : false;
    const found = await Promise.all(
      VARIANTS.map(async (v) => {
        const r = await fetch(`${MODELS_URL}model_${v}.onnx`, { method: "HEAD" }).catch(() => null);
        // a dev server answers unknown paths with the app's index.html
        return r?.ok && !(r.headers.get("content-type") ?? "").includes("text/html") ? v : null;
      }),
    );
    const available = found.filter((v): v is Variant => v !== null);
    const { config } = useInference.getState();
    const patch: { -readonly [K in keyof InferenceConfig]?: InferenceConfig[K] } = {};
    if (!webgpu && config.runtime === "webgpu") patch.runtime = "wasm";
    if (!available.includes(config.variant) && available[0]) patch.variant = available[0];
    useInference.setState({ webgpu, available });
    if (Object.keys(patch).length) useInference.getState().setConfig(patch);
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
    if (this.active && b && zoomOk && imagery && s.available !== null) {
      const layer = layerKeyOf(s.config, imagery.id);
      const snap: Snapshot = { config: s.config, imagery, layer };
      jobs = viewTiles(b).map((t) => {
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
    useInference.setState({
      inFlight: this.scheduler.inFlight,
      queued: this.scheduler.queued,
      dropped: this.scheduler.dropped,
      jobs: [
        ...this.scheduler.queuedJobs.map((j) => ({ x: j.x, y: j.y, state: "queued" as const })),
        ...running.map((k) => {
          const [x, y] = (k.split("|").at(-1) ?? "0/0").split("/").map(Number);
          return { x: x ?? 0, y: y ?? 0, state: "running" as const };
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
      const m = await model.rpc.call<ModelResult>({ type: "run", url: tileUrlOf(imagery.template, job.x, job.y) });
      let instancesMs = 0;
      let polygonsMs = 0;
      let features: Feature[] = [];
      if (m.maps) {
        const interior = m.maps.slice(0, 512 * 512);
        if (config.post === "python") {
          const py = await this.ensurePy();
          const r = await py.call<PyResult>(
            { type: "full", maps: m.maps, x: job.x, y: job.y, regularise: config.regularise },
            [m.maps.buffer],
          );
          instancesMs = r.instancesMs ?? 0;
          polygonsMs = r.polygonsMs;
          features = r.features;
        } else {
          const rust = await this.ensureRust();
          const mode = config.regularise ? "instances" : "polygons";
          const r = await rust.call<RustResult>({ type: "run", maps: m.maps, x: job.x, y: job.y, mode }, [
            m.maps.buffer,
          ]);
          instancesMs = r.instancesMs;
          polygonsMs = r.polygonsMs;
          features = r.features ?? [];
          if (config.regularise && r.labels) {
            const py = await this.ensurePy();
            const o = await py.call<PyResult>({ type: "outlines", labels: r.labels, interior, x: job.x, y: job.y }, [
              r.labels.buffer,
              interior.buffer,
            ]);
            polygonsMs = o.polygonsMs;
            features = o.features;
          }
        }
      }
      this.store(snap, job, features, {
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
    const label = configLabel(config).split(" · ").slice(0, 2).join(" · ");
    const ready = (async () => {
      useInference.setState({ phase: `Loading model ${label}…` });
      const t = now();
      try {
        const r = await rpc.call<ModelReady>({
          type: "init",
          ortBase: ORT_URL,
          modelUrl: `${MODELS_URL}model_${config.variant}.onnx`,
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

  private async ensureRust(): Promise<Rpc> {
    if (!this.rust) {
      const rpc = new Rpc(new Worker(new URL("../../workers/rust.worker.ts", import.meta.url), { type: "module" }));
      const ready = (async () => {
        const t = now();
        const r = await rpc.call<{ initMs: number }>({ type: "init", settings: POST_SETTINGS });
        this.oneTime({ what: "rust", ms: now() - t, detail: { initMs: r.initMs } });
      })();
      this.rust = { rpc, ready };
    }
    await this.rust.ready;
    return this.rust.rpc;
  }

  private async ensurePy(): Promise<Rpc> {
    if (!this.py) {
      const rpc = new Rpc(new Worker(new URL("../../workers/pyodide.worker.ts", import.meta.url), { type: "module" }));
      const ready = (async () => {
        useInference.setState({ phase: "Starting Pyodide (≈57 MB once)…" });
        const t = now();
        try {
          const r = await rpc.call<PyReady>({ type: "init", settings: POST_SETTINGS });
          this.oneTime({ what: "pyodide", ms: now() - t, detail: { ...r } });
        } finally {
          useInference.setState({ phase: null });
        }
      })();
      ready.catch(() => {
        this.py = null;
      });
      this.py = { rpc, ready };
    }
    await this.py.ready;
    return this.py.rpc;
  }

  private oneTime(c: OneTimeCost): void {
    useInference.setState((s) => ({ oneTime: [...s.oneTime, c] }));
  }
}

export const engine = new Engine();

// for driving and checking the mode from a browser test (bench/e2e.mjs); dev builds only
if (import.meta.env.DEV) Object.assign(window, { __inference: useInference });
