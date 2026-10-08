import { layerKey, type LayerSpec, type PaneLayer } from "./layers";

// what the viewer remembers between reloads, in localStorage. A shared link (URL hash) still wins over it for project and camera
const KEY = "mosaic-viewer:prefs:v1";

export interface LayerPref {
  readonly visible: boolean;
  readonly opacity: number;
}

export interface Prefs {
  readonly datasetId?: string;
  readonly projectId?: number;
  readonly modelId?: string | null;
  // projects the user starred, which the project list shows first
  readonly starred: readonly number[];
  readonly layers: Readonly<Record<string, LayerPref>>;
}

// model channels are remembered by channel name alone, so mask/boundary/contact look the same whichever model is picked
export const prefKey = (s: LayerSpec): string => (s.kind === "pred" ? `pred:${s.channel}` : layerKey(s));

const isLayerPref = (v: unknown): v is LayerPref =>
  typeof v === "object" &&
  v !== null &&
  "visible" in v &&
  typeof v.visible === "boolean" &&
  "opacity" in v &&
  typeof v.opacity === "number";

export function loadPrefs(): Prefs {
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(KEY) ?? "null");
    if (typeof raw !== "object" || raw === null) return { layers: {}, starred: [] };
    const r = raw as Record<string, unknown>;
    const layers =
      typeof r.layers === "object" && r.layers !== null
        ? Object.entries(r.layers).filter((e): e is [string, LayerPref] => isLayerPref(e[1]))
        : [];
    return {
      ...(typeof r.datasetId === "string" && { datasetId: r.datasetId }),
      ...(typeof r.projectId === "number" && { projectId: r.projectId }),
      ...((typeof r.modelId === "string" || r.modelId === null) && { modelId: r.modelId }),
      layers: Object.fromEntries(layers),
      starred: Array.isArray(r.starred) ? r.starred.filter((id): id is number => typeof id === "number") : [],
    };
  } catch {
    return { layers: {}, starred: [] }; // unreadable or storage blocked: start from the defaults
  }
}

export function savePrefs(prefs: Prefs): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(prefs));
  } catch {
    // storage full or blocked; the viewer works the same, it just forgets
  }
}

export function applyLayerPrefs(layers: readonly PaneLayer[], prefs: Prefs): PaneLayer[] {
  return layers.map((l) => ({ ...l, ...prefs.layers[prefKey(l.spec)] }));
}

// layers not on screen right now (a model's channels while none is picked) keep what was stored for them
export function mergeLayerPrefs(stored: Prefs["layers"], layers: readonly PaneLayer[]): Record<string, LayerPref> {
  return {
    ...stored,
    ...Object.fromEntries(layers.map((l) => [prefKey(l.spec), { visible: l.visible, opacity: l.opacity }])),
  };
}
