import { beforeEach, describe, expect, it, vi } from "vitest";

import { type Patch } from "@/core/patches";

import { useVector } from "./vectorSearch";

const a: Patch = { project: 1, x: 10, y: 20, row: 3, col: 4 };
const b: Patch = { project: 1, x: 10, y: 20, row: 3, col: 5 };

beforeEach(() => {
  vi.useFakeTimers();
  useVector.setState({ api: null, positives: [], negatives: [], results: null });
});

describe("clicking a patch", () => {
  it("marks it positive the first time", () => {
    useVector.getState().cycle(a);
    expect(useVector.getState().positives).toEqual([a]);
    expect(useVector.getState().negatives).toEqual([]);
  });

  it("makes it negative the second time", () => {
    useVector.getState().cycle(a);
    useVector.getState().cycle(a);
    expect(useVector.getState().positives).toEqual([]);
    expect(useVector.getState().negatives).toEqual([a]);
  });

  it("takes the mark away the third time", () => {
    for (let i = 0; i < 3; i++) useVector.getState().cycle(a);
    expect(useVector.getState().positives).toEqual([]);
    expect(useVector.getState().negatives).toEqual([]);
  });

  it("keeps other patches as they are", () => {
    useVector.getState().cycle(a);
    useVector.getState().cycle(b);
    useVector.getState().cycle(b);
    expect(useVector.getState().positives).toEqual([a]);
    expect(useVector.getState().negatives).toEqual([b]);
  });

  it("clears everything", () => {
    useVector.getState().cycle(a);
    useVector.getState().cycle(b);
    useVector.getState().clearMarks();
    expect(useVector.getState().positives).toEqual([]);
    expect(useVector.getState().negatives).toEqual([]);
  });
});
