import { type ChannelName } from "@/core/manifest";

// what a pane can show; `pred` layers name a prediction set and one of its channels
export type LayerSpec =
  | { readonly kind: "osm" }
  | { readonly kind: "oam" }
  | { readonly kind: "imagery" }
  | { readonly kind: "gt" }
  | { readonly kind: "pred"; readonly set: string; readonly channel: ChannelName };

export interface PaneLayer {
  readonly spec: LayerSpec;
  readonly visible: boolean;
  readonly opacity: number;
}

export const layerKey = (s: LayerSpec): string => (s.kind === "pred" ? `pred:${s.set}:${s.channel}` : s.kind);

export type LayerGroup = "model" | "dataset" | "map";

// the panel lists groups top-most first, matching the map's stacking
export const LAYER_GROUPS: readonly { readonly id: LayerGroup; readonly title: string }[] = [
  { id: "model", title: "Model" },
  { id: "dataset", title: "Dataset" },
  { id: "map", title: "Map" },
];

export function layerGroup(s: LayerSpec): LayerGroup {
  if (s.kind === "pred") return "model";
  return s.kind === "gt" ? "dataset" : "map";
}

export const defaultLayers = (): PaneLayer[] => [
  { spec: { kind: "osm" }, visible: true, opacity: 1 },
  { spec: { kind: "oam" }, visible: true, opacity: 1 },
  { spec: { kind: "imagery" }, visible: false, opacity: 1 },
  { spec: { kind: "gt" }, visible: true, opacity: 0.6 },
];
