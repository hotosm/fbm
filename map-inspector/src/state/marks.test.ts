import { beforeEach, describe, expect, it, vi } from "vitest";

import { loadMarks, saveMarks } from "./marks";

const store = new Map<string, string>();
beforeEach(() => {
  store.clear();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => store.set(k, v),
  });
});

const a = { project: 1, x: 2, y: 3, row: 4, col: 5 };
const b = { project: 1, x: 2, y: 3, row: 4, col: 6 };

describe("search marks", () => {
  it("come back as they were saved", () => {
    saveMarks({ positives: [a], negatives: [b] });
    expect(loadMarks()).toEqual({ positives: [a], negatives: [b] });
  });

  it("are empty when nothing was saved", () => {
    expect(loadMarks()).toEqual({ positives: [], negatives: [] });
  });

  it("drop what is not a patch, and survive unreadable storage", () => {
    store.set(
      "mosaic-viewer:search-marks:v1",
      JSON.stringify({ positives: [a, { project: "x" }, 7, null], negatives: "no" }),
    );
    expect(loadMarks()).toEqual({ positives: [a], negatives: [] });
    store.set("mosaic-viewer:search-marks:v1", "{not json");
    expect(loadMarks()).toEqual({ positives: [], negatives: [] });
  });

  it("keep working when storage refuses to write", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => null,
      setItem: () => {
        throw new DOMException("full", "QuotaExceededError");
      },
    });
    expect(() => {
      saveMarks({ positives: [a], negatives: [] });
    }).not.toThrow();
  });
});
