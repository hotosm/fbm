import { describe, expect, it } from "vitest";

import { type CompareConfig } from "@/state/compare";
import { layerKey } from "@/state/layers";

import { commonChannels, compareLayers, resolveSides } from "./layers";

const config = (patch: Partial<CompareConfig> = {}): CompareConfig => ({
  subject: "models",
  mode: "side",
  channel: "mask",
  base: "oam",
  opacity: 0.8,
  groundTruth: false,
  models: { a: null, b: null },
  datasets: { a: "v0", b: "v1" },
  ...patch,
});
const asym = { id: "asym", label: "asym", channels: ["mask", "boundary", "contact"], polygons: true } as const;
const hotv5 = { id: "hotv5", label: "hotv5", channels: ["mask", "boundary"], polygons: true } as const;
const plain = { id: "plain", label: "plain", channels: ["mask"], polygons: false } as const;

describe("resolveSides", () => {
  it("falls back to the first two models, and to the one model on both sides", () => {
    expect(resolveSides(config(), [asym, hotv5])).toEqual({ a: "asym", b: "hotv5" });
    expect(resolveSides(config(), [asym])).toEqual({ a: "asym", b: "asym" });
    expect(resolveSides(config(), [])).toBeNull();
  });

  it("keeps a chosen model and replaces one that no longer exists", () => {
    expect(resolveSides(config({ models: { a: "hotv5", b: "gone" } }), [asym, hotv5])).toEqual({
      a: "hotv5",
      b: "hotv5",
    });
  });

  it("uses the datasets as they are when comparing datasets", () => {
    expect(resolveSides(config({ subject: "datasets" }), [])).toEqual({ a: "v0", b: "v1" });
  });
});

describe("commonChannels", () => {
  it("lists only the channels both models have", () => {
    expect(commonChannels({ a: "asym", b: "hotv5" }, [asym, hotv5])).toEqual(["mask", "boundary", "polygons"]);
  });

  it("offers polygons only when both models have them", () => {
    expect(commonChannels({ a: "asym", b: "plain" }, [asym, plain])).toEqual(["mask"]);
  });
});

describe("compareLayers", () => {
  it("draws each side's model channel over the same base", () => {
    const l = compareLayers(config(), { a: "asym", b: "hotv5" }, "mask", "v0");
    expect(l.a.map((x) => layerKey(x.spec))).toEqual(["osm", "oam", "imagery@v0", "coverage@v0", "pred:asym:mask"]);
    expect(l.b.at(-1)?.spec).toEqual({ kind: "pred", set: "hotv5", channel: "mask" });
    expect(l.a.find((x) => x.spec.kind === "oam")?.visible).toBe(true);
    expect(l.a.find((x) => x.spec.kind === "imagery")?.visible).toBe(false);
  });

  it("draws each side's polygons when that is what is compared", () => {
    const l = compareLayers(config({ channel: "polygons" }), { a: "asym", b: "hotv5" }, "polygons", "v0");
    expect(l.a.at(-1)?.spec).toEqual({ kind: "polygons", set: "asym" });
    expect(l.diff.at(-1)?.spec).toEqual({
      kind: "diff",
      a: { kind: "polygons", set: "asym" },
      b: { kind: "polygons", set: "hotv5" },
    });
  });

  it("draws each dataset's ground truth when comparing datasets", () => {
    const l = compareLayers(config({ subject: "datasets" }), { a: "v0", b: "v1" }, "mask", "v0");
    expect(l.a.at(-1)?.spec).toEqual({ kind: "gt", dataset: "v0" });
    expect(l.b.at(-1)?.spec).toEqual({ kind: "gt", dataset: "v1" });
  });

  it("greys out what each side's own dataset lacks", () => {
    const veil = (stack: { spec: Parameters<typeof layerKey>[0] }[]): string[] =>
      stack.filter((x) => x.spec.kind === "coverage").map((x) => layerKey(x.spec));
    const datasets = compareLayers(config({ subject: "datasets" }), { a: "v0", b: "v1" }, "mask", "v0");
    expect(veil(datasets.a)).toEqual(["coverage@v0"]);
    expect(veil(datasets.b)).toEqual(["coverage@v1"]);
    // comparing models there is one dataset, so both sides share its veil
    const models = compareLayers(config(), { a: "asym", b: "hotv5" }, "mask", "v0");
    expect(veil(models.a)).toEqual(veil(models.b));
  });

  it("puts ground truth under the models only when asked", () => {
    expect(compareLayers(config(), { a: "asym", b: "hotv5" }, "mask", "v0").a.map((x) => x.spec.kind)).not.toContain(
      "gt",
    );
    const l = compareLayers(config({ groundTruth: true }), { a: "asym", b: "hotv5" }, "mask", "v0");
    expect(l.a.map((x) => x.spec.kind)).toEqual(["osm", "oam", "imagery", "coverage", "gt", "pred"]);
  });

  it("makes one difference layer from both sides", () => {
    const l = compareLayers(config(), { a: "asym", b: "hotv5" }, "mask", "v0");
    expect(layerKey(l.diff.at(-1)?.spec ?? { kind: "osm" })).toBe("diff:pred:asym:mask|pred:hotv5:mask");
  });

  it("blinks by showing one of the two layers, or just one when both sides are the same", () => {
    const sides = { a: "asym", b: "hotv5" };
    const visible = (showsB: boolean): string[] =>
      compareLayers(config(), sides, "mask", "v0")
        .blink(showsB)
        .filter((x) => x.spec.kind === "pred" && x.visible)
        .map((x) => layerKey(x.spec));
    expect(visible(false)).toEqual(["pred:asym:mask"]);
    expect(visible(true)).toEqual(["pred:hotv5:mask"]);
    expect(
      compareLayers(config(), { a: "asym", b: "asym" }, "mask", "v0")
        .blink(true)
        .filter((x) => x.spec.kind === "pred"),
    ).toHaveLength(1);
  });
});
