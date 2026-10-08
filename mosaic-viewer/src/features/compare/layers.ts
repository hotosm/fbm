import { type ChannelName, CHANNELS } from "@/core/manifest";
import { type PredictionInfo } from "@/sources/types";
import { type CompareConfig, type Pair } from "@/state/compare";
import { layerKey, type LayerSpec, type PaneLayer } from "@/state/layers";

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

// the channels both models have; comparing models only makes sense on one they share
export function commonChannels(sides: Sides, models: readonly PredictionInfo[]): ChannelName[] {
  const has = (id: string): readonly ChannelName[] => models.find((m) => m.id === id)?.channels ?? [];
  return CHANNELS.filter((ch) => has(sides.a).includes(ch) && has(sides.b).includes(ch));
}

const layer = (spec: LayerSpec, visible: boolean, opacity: number): PaneLayer => ({ spec, visible, opacity });

// what one side draws: a model's channel, or a dataset's ground truth
export function contentSpec(c: CompareConfig, side: string, channel: ChannelName): LayerSpec {
  return c.subject === "models" ? { kind: "pred", set: side, channel } : { kind: "gt", dataset: side };
}

export interface CompareLayers {
  readonly a: PaneLayer[]; // for side-by-side and swipe
  readonly b: PaneLayer[];
  readonly diff: PaneLayer[]; // one map showing where the sides agree
  readonly blink: (showsB: boolean) => PaneLayer[]; // one map showing A or B
}

// every layer stack of the comparison from one configuration. `datasetId` is the dataset behind the base imagery and, when comparing
// models, behind the ground truth that can be shown under them
export function compareLayers(c: CompareConfig, sides: Sides, channel: ChannelName, datasetId: string): CompareLayers {
  const base = [
    layer({ kind: "osm" }, true, 1),
    layer({ kind: "oam" }, c.base === "oam", 1),
    layer({ kind: "imagery", dataset: datasetId }, c.base === "imagery", 1),
  ];
  const under = c.subject === "models" && c.groundTruth ? [layer({ kind: "gt", dataset: datasetId }, true, 0.5)] : [];
  const a = contentSpec(c, sides.a, channel);
  const b = contentSpec(c, sides.b, channel);
  const stack = (...content: PaneLayer[]): PaneLayer[] => [...base, ...under, ...content];
  return {
    a: stack(layer(a, true, c.opacity)),
    b: stack(layer(b, true, c.opacity)),
    diff: stack(layer({ kind: "diff", a, b }, true, c.opacity)),
    // both stacks on one map, one hidden; with the same thing on both sides there is only one layer to show
    blink: (showsB) =>
      layerKey(a) === layerKey(b)
        ? stack(layer(a, true, c.opacity))
        : stack(layer(a, !showsB, c.opacity), layer(b, showsB, c.opacity)),
  };
}
