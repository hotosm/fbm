import { create } from "zustand";

import { type Patch, samePatch, type ScoredPatch } from "@/core/patches";
import { configuredApi, type LabelFilter, type SearchResponse, type VectorApi } from "@/sources/vector";
import { useDatasetSpecs } from "@/state/datasets";
import { loadMarks, saveMarks } from "@/state/marks";
import { useSession } from "@/state/session";

const GROUPS = 40; // results asked for

interface VectorState {
  readonly api: VectorApi | null;
  readonly positives: readonly Patch[];
  readonly negatives: readonly Patch[];
  readonly labels: LabelFilter; // which patches a search matches
  readonly strip: "results" | "positives" | "negatives"; // what the strip under the bar lists: the matches, or the marked examples
  readonly focus: readonly ScoredPatch[]; // the patches of the match the map was sent to, to outline there
  readonly results: SearchResponse | null;
  readonly searching: boolean;
  readonly error: string | null;
  init: () => Promise<void>;
  cycle: (patch: Patch) => void;
  clearMarks: () => void;
  set: (patch: Partial<Pick<VectorState, "labels" | "focus" | "strip">>) => void;
  search: () => Promise<void>;
}

let searchTimer: ReturnType<typeof setTimeout> | undefined;
let inFlight: AbortController | undefined;

const messageOf = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export const useVector = create<VectorState>((set, get) => ({
  api: configuredApi(),
  positives: [],
  negatives: [],
  labels: "all",
  strip: "results",
  focus: [],
  results: null,
  searching: false,
  error: null,

  async init() {
    const { api } = get();
    if (!api) return;
    try {
      const meta = await api.meta();
      // the labels the index knows (which patch is under a label) are those of its dataset: show the same ones on the map
      const revision = meta.dataset.split("@")[1];
      if (
        revision &&
        revision !== useSession.getState().datasetId &&
        useDatasetSpecs.getState().specs.some((d) => d.id === revision)
      )
        await useSession.getState().selectDataset(revision);
      set({ ...loadMarks(), results: null, focus: [], error: null });
      await get().search();
    } catch (e) {
      set({ error: messageOf(e) });
    }
  },

  // a click marks a patch positive, a second click makes it negative, a third takes the mark away
  cycle(patch) {
    const { positives, negatives } = get();
    const without = (list: readonly Patch[]): Patch[] => list.filter((p) => !samePatch(p, patch));
    if (positives.some((p) => samePatch(p, patch)))
      set({ positives: without(positives), negatives: [...negatives, patch] });
    else if (negatives.some((p) => samePatch(p, patch))) set({ negatives: without(negatives) });
    else set({ positives: [...positives, patch] });
    changed();
  },

  clearMarks() {
    set({ positives: [], negatives: [], results: null });
    changed();
  },

  set: (patch) => {
    set(patch);
  },

  async search() {
    const { api, positives, negatives, labels } = get();
    if (!api || positives.length === 0) {
      set({ results: null });
      return;
    }
    inFlight?.abort();
    const controller = new AbortController();
    inFlight = controller;
    set({ searching: true });
    try {
      const results = await api.search({ positives, negatives }, GROUPS, labels, controller.signal);
      if (!controller.signal.aborted) set({ results, focus: [], searching: false, error: null });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") return;
      set({ searching: false, error: messageOf(e) });
    }
  },
}));

// the marks are kept in this browser, and a search follows every change
function changed(): void {
  const { positives, negatives } = useVector.getState();
  saveMarks({ positives, negatives });
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    void useVector.getState().search();
  }, 150);
}
