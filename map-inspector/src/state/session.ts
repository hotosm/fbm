import { create } from "zustand";

import { markAction } from "@/core/activity";
import { discoverHubPredictions } from "@/sources/hf/predictions";
import { discoverDatasets, discoverPredictions } from "@/sources/local/discover";
import { type DataFolder, httpFolder, pickFolder } from "@/sources/local/folder";
import { ParquetPredictions, type PredictionFileSpec } from "@/sources/predictions";
import { type DatasetProvider, type PredictionInfo, type PredictionProvider, type ProjectInfo } from "@/sources/types";

import { useCompare } from "./compare";
import { discoverHubDatasets, getDataset, useDatasetSpecs } from "./datasets";
import { CORNERS_OPACITY, defaultLayers, layerKey, type PaneLayer, POLYGONS_OPACITY } from "./layers";
import { applyLayerPrefs, loadPrefs, mergeLayerPrefs, savePrefs } from "./prefs";

export interface Camera {
  readonly lat: number;
  readonly lon: number;
  readonly zoom: number;
}

export type View = "explore" | "compare";
// what the Explore view is for: looking, editing labels (not built yet), searching the dataset by example, or running a model in the browser
export type ExploreMode = "view" | "edit" | "search" | "inference";

interface Session {
  view: View;
  exploreMode: ExploreMode;
  datasetId: string;
  dataset: DatasetProvider | null;
  projects: readonly ProjectInfo[];
  predictions: PredictionProvider | null;
  predictionList: readonly PredictionInfo[];
  modelId: string | null;
  folderName: string | null;
  error: string | null;
  projectId: number | null;
  starred: readonly number[];
  layers: readonly PaneLayer[];
  camera: Camera;
  init: () => Promise<void>;
  selectDataset: (id: string) => Promise<void>;
  selectProject: (id: number, camera?: Camera) => void;
  toggleStar: (projectId: number) => void;
  setView: (view: View) => void;
  setExploreMode: (mode: ExploreMode) => void;
  selectModel: (id: string) => void;
  openFolder: () => Promise<void>;
  setCamera: (camera: Camera) => void;
  updateLayer: (key: string, patch: Partial<Pick<PaneLayer, "visible" | "opacity">>) => void;
}

const fail = (e: unknown): void => {
  useSession.setState({ error: e instanceof Error ? e.message : String(e) });
};

// the model's channels sit above the dataset layers, its polygons (when it has them) and their corners above those; `mask` starts
// visible, the rest are one click away
function withModel(layers: readonly PaneLayer[], model: PredictionInfo | undefined): PaneLayer[] {
  const base = layers.filter((l) => l.spec.kind !== "pred" && l.spec.kind !== "polygons" && l.spec.kind !== "corners");
  const channels = (model?.channels ?? []).map((channel, i): PaneLayer => ({
    spec: { kind: "pred", set: model?.id ?? "", channel },
    visible: i === 0,
    opacity: 0.85,
  }));
  const polygons: PaneLayer[] = model?.polygons
    ? [
        { spec: { kind: "polygons", set: model.id }, visible: false, opacity: POLYGONS_OPACITY },
        { spec: { kind: "corners", set: model.id }, visible: false, opacity: CORNERS_OPACITY },
      ]
    : [];
  return applyLayerPrefs([...base, ...channels, ...polygons], loadPrefs());
}

const saved = loadPrefs();

export const useSession = create<Session>((set, get) => ({
  view: "explore",
  exploreMode: "view",
  datasetId: saved.datasetId ?? "",
  dataset: null,
  projects: [],
  predictions: null,
  predictionList: [],
  modelId: saved.modelId ?? null, // stays until a folder shows up that has it; saving must not forget it meanwhile
  folderName: null,
  error: null,
  projectId: saved.projectId ?? null,
  starred: saved.starred,
  layers: applyLayerPrefs(defaultLayers(), saved),
  camera: { lat: 20, lon: 0, zoom: 2 },

  async init() {
    markAction(); // opening the viewer is a load the user is waiting for
    try {
      const folder = await httpFolder();
      const [hub, local] = await Promise.all([discoverHubDatasets(), folder ? discoverDatasets(folder) : []]);
      useDatasetSpecs.getState().setSources(hub, local);
      const specs = useDatasetSpecs.getState().specs;
      const compared = useCompare.getState().datasets;
      if (!specs.some((d) => d.id === compared.a) || !specs.some((d) => d.id === compared.b))
        useCompare.getState().set({ datasets: { a: specs[0]?.id ?? "", b: specs[1]?.id ?? specs[0]?.id ?? "" } });
      // the remembered dataset if it is still offered (a local one only exists once the folder was read), else the first
      const id = [saved.datasetId, get().datasetId].find((i) => specs.some((d) => d.id === i)) ?? specs[0]?.id ?? "";
      hubPredictions = await discoverHubPredictions();
      await Promise.all([get().selectDataset(id), attachPredictions(folder)]);
    } catch (e) {
      fail(e);
    }
  },

  async selectDataset(id) {
    const dataset = getDataset(id);
    if (!dataset) return;
    markAction();
    set({ datasetId: id, dataset, projects: [], error: null });
    try {
      const projects = await dataset.listProjects();
      // a slower, superseded load must not overwrite the dataset picked since
      if (get().dataset === dataset) set({ projects });
    } catch (e) {
      fail(e);
    }
  },

  selectProject: (projectId, camera) => {
    markAction();
    set((s) => ({ projectId, camera: camera ?? s.camera }));
  },

  toggleStar: (id) => {
    set((s) => ({ starred: s.starred.includes(id) ? s.starred.filter((x) => x !== id) : [...s.starred, id] }));
  },

  setView: (view) => {
    markAction();
    set({ view });
  },

  setExploreMode: (exploreMode) => {
    set({ exploreMode });
  },

  selectModel: (id) => {
    markAction();
    set((s) => ({
      modelId: id,
      layers: withModel(
        s.layers,
        s.predictionList.find((p) => p.id === id),
      ),
    }));
  },

  async openFolder() {
    markAction();
    try {
      await attachPredictions(await pickFolder());
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) fail(e);
    }
  },

  setCamera: (camera) => {
    set({ camera });
  },

  updateLayer: (key, patch) => {
    if (patch.visible !== undefined) markAction(); // showing a layer is what makes it load; its opacity never does
    set((s) => ({ layers: s.layers.map((l) => (layerKey(l.spec) === key ? { ...l, ...patch } : l)) }));
  },
}));

// every change is written straight away: a toggle followed by a quick reload must not be lost, and the writes are a few hundred bytes
useSession.subscribe((s) => {
  savePrefs({
    datasetId: s.datasetId,
    ...(s.projectId !== null && { projectId: s.projectId }),
    modelId: s.modelId,
    starred: s.starred,
    layers: mergeLayerPrefs(loadPrefs().layers, s.layers),
  });
});

// the prediction sets of the hub repo, which every session offers; a folder's sets are added to them, and win on the same id
let hubPredictions: readonly PredictionFileSpec[] = [];

async function attachPredictions(folder: DataFolder | null): Promise<void> {
  const local = folder ? await discoverPredictions(folder) : [];
  const taken = new Set(local.map((s) => s.id));
  const predictions = new ParquetPredictions([...local, ...hubPredictions.filter((s) => !taken.has(s.id))]);
  const list = await predictions.list();
  // the chosen (or remembered) model carries over if this folder has one of that name; otherwise the first model is picked, so there
  // is always a model on screen when there is one to show
  const model = list.find((p) => p.id === useSession.getState().modelId) ?? list[0];
  useSession.setState((s) => ({
    predictions,
    predictionList: list,
    modelId: model?.id ?? null,
    layers: withModel(s.layers, model),
    folderName: folder?.name ?? null,
  }));
}
