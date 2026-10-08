import { beforeEach, describe, expect, it, vi } from "vitest";

import { loadPrefs, savePrefs } from "./prefs";

const store = new Map<string, string>();
beforeEach(() => {
  store.clear();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => store.set(k, v),
  });
});

const KEY = "mosaic-viewer:prefs:v1";
const layers = {
  gt: { visible: true, opacity: 0.6 },
  coverage: { visible: true, opacity: 1 },
  osm: { visible: false, opacity: 1 },
};

describe("prefs", () => {
  it("drops the ground truth and veil opacities saved before they became opaque, and keeps everything else", () => {
    store.set(KEY, JSON.stringify({ layers, starred: [7] }));
    const p = loadPrefs();
    expect(Object.keys(p.layers)).toEqual(["osm"]);
    expect(p.starred).toEqual([7]);
  });

  it("keeps them once they were saved by this version", () => {
    savePrefs({ layers, starred: [] });
    expect(Object.keys(loadPrefs().layers).sort()).toEqual(["coverage", "gt", "osm"]);
  });
});
