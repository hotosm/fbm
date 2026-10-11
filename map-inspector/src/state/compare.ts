import { create } from "zustand";

import { markAction } from "@/core/activity";
import { type Overlay } from "@/core/manifest";

export type CompareSubject = "models" | "datasets";
// side by side: two maps; swipe: one over the other behind a divider; blink: one map flipping between the two; diff: where they agree
export type CompareMode = "side" | "swipe" | "blink" | "diff";
export type CompareBase = "oam" | "imagery" | "osm";

export interface Pair<T> {
  readonly a: T;
  readonly b: T;
}

// what the two sides show; the choice of dataset or model per side lives in `models` / `datasets`
export interface CompareConfig {
  readonly subject: CompareSubject;
  readonly mode: CompareMode;
  readonly channel: Overlay; // a channel of the models, or their polygons
  readonly base: CompareBase;
  readonly opacity: number;
  readonly groundTruth: boolean;
  // null until the models are known; the first two are used then
  readonly models: Pair<string | null>;
  readonly datasets: Pair<string>;
}

interface CompareStore extends CompareConfig {
  // the swipe divider (0..1 from the left) and the blink state, which change far more often than the rest
  readonly swipe: number;
  readonly blinkShowsB: boolean;
  readonly blinkPlaying: boolean;
  readonly set: (patch: Partial<CompareConfig>) => void;
  readonly setSide: (side: "a" | "b", id: string) => void;
  readonly swap: () => void;
  readonly setSwipe: (swipe: number) => void;
  readonly setBlink: (patch: { showsB?: boolean; playing?: boolean }) => void;
}

export const useCompare = create<CompareStore>((set) => ({
  subject: "models",
  mode: "side",
  channel: "mask",
  base: "oam",
  opacity: 0.85,
  groundTruth: false,
  models: { a: null, b: null },
  datasets: { a: "", b: "" }, // the first two versions once they are known (see session init)
  swipe: 0.5,
  blinkShowsB: false,
  blinkPlaying: true,

  set: (patch) => {
    markAction();
    set(patch);
  },
  setSide: (side, id) => {
    markAction();
    set((s) =>
      s.subject === "models" ? { models: { ...s.models, [side]: id } } : { datasets: { ...s.datasets, [side]: id } },
    );
  },
  swap: () => {
    markAction();
    set((s) => ({ models: { a: s.models.b, b: s.models.a }, datasets: { a: s.datasets.b, b: s.datasets.a } }));
  },
  setSwipe: (swipe) => {
    set({ swipe });
  },
  setBlink: ({ showsB, playing }) => {
    set((s) => ({ blinkShowsB: showsB ?? s.blinkShowsB, blinkPlaying: playing ?? s.blinkPlaying }));
  },
}));
