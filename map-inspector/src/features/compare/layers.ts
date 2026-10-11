import { type Overlay, OVERLAYS } from "@/core/manifest";
import { type PredictionInfo } from "@/sources/types";
import { type CompareConfig, type Pair } from "@/state/compare";
import { COVERAGE_OPACITY, GT_OPACITY, layerKey, type LayerSpec, type PaneLayer } from "@/state/layers";

// ids of what each side shows: prediction sets when comparing models, dataset ids when comparing datasets
export type Sides = Pair<string>;

// the models' ids, or the dataset ids, falling back to the first two available; null while there is nothing to compare
export function resolveSides(c: CompareConfig, models: readonly PredictionInfo[]): Sides | null {
  if (c.subject === "datasets") return c.datasets.a && c.datasets.b ? c.datasets : null;
  const first = models[0]?.id;
  if (!first) return null;
  const known = (id: string | null): id is string => id !== null && models.some((m) => m.id === id);
  return { a: known(c.models.a) ? c.models.a : first, b: known(c.models.b) ? c.models.b : (models[1]?.id ?? first) };
}

// the channels both models have, and their polygons when both have them; comparing models only makes sense on one they share
export function commonChannels(sides: Sides, models: readonly PredictionInfo[]): Overlay[] {
  const has = (id: string): readonly Overlay[] => {
    const m = models.find((p) => p.id === id);
    return m ? [...m.channels, ...(m.polygons ? (["polygons"] as const) : [])] : [];
  };
  return OVERLAYS.filter((ch) => has(sides.a).includes(ch) && has(sides.b).includes(ch));
}

const layer = (spec: LayerSpec, visible: boolean, opacity: number): PaneLayer => ({ spec, visible, opacity });

// what one side draws: a model's channel or polygons, or a dataset's ground truth
export function contentSpec(c: CompareConfig, side: string, channel: Overlay): LayerSpec {
  if (c.subject !== "models") return { kind: "gt", dataset: side };
  return channel === "polygons" ? { kind: "polygons", set: side } : { kind: "pred", set: side, channel };
}

export interface CompareLayers {
  readonly a: PaneLayer[]; // for side-by-side and swipe
  readonly b: PaneLayer[];
  readonly diff: PaneLayer[]; // one map showing where the sides agree
  readonly blink: (showsB: boolean) => PaneLayer[]; // one map showing A or B
}

// every layer stack of the comparison from one configuration. `datasetId` is the dataset behind the base imagery and, when comparing
// models, behind the ground truth that can be shown under them
export function compareLayers(c: CompareConfig, sides: Sides, channel: Overlay, datasetId: string): CompareLayers {
  // comparing datasets, each side greys out what its own dataset lacks; comparing models they share one dataset
  const datasetOf = (side: "a" | "b"): string => (c.subject === "datasets" ? sides[side] : datasetId);
  const base = [
    layer({ kind: "osm" }, true, 1),
    layer({ kind: "oam" }, c.base === "oam", 1),
    layer({ kind: "imagery", dataset: datasetId }, c.base === "imagery", 1),
  ];
  const veil = (side: "a" | "b", visible = true): PaneLayer =>
    layer({ kind: "coverage", dataset: datasetOf(side) }, visible, COVERAGE_OPACITY);
  const under =
    c.subject === "models" && c.groundTruth ? [layer({ kind: "gt", dataset: datasetId }, true, GT_OPACITY)] : [];
  const a = contentSpec(c, sides.a, channel);
  const b = contentSpec(c, sides.b, channel);
  const stack = (veils: PaneLayer[], ...content: PaneLayer[]): PaneLayer[] => [...base, ...veils, ...under, ...content];
  return {
    a: stack([veil("a")], layer(a, true, c.opacity)),
    b: stack([veil("b")], layer(b, true, c.opacity)),
    diff: stack([veil("a")], layer({ kind: "diff", a, b }, true, c.opacity)),
    // both stacks on one map, one hidden; with the same thing on both sides there is only one layer to show
    blink: (showsB) =>
      layerKey(a) === layerKey(b)
        ? stack([veil("a")], layer(a, true, c.opacity))
        : stack(
            layerKey(veil("a").spec) === layerKey(veil("b").spec)
              ? [veil("a")]
              : [veil("a", !showsB), veil("b", showsB)],
            layer(a, !showsB, c.opacity),
            layer(b, showsB, c.opacity),
          ),
  };
}
