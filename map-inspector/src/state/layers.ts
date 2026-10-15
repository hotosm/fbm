import { type ChannelName } from "@/core/manifest";

// what a pane can show; `pred` layers name a prediction set and one of its channels. `imagery` and `gt` follow the selected dataset
// unless they name one (the comparison view shows two at once), and `diff` is where two other layers agree and disagree
export type LayerSpec =
  | { readonly kind: "osm" }
  | { readonly kind: "oam" }
  | { readonly kind: "imagery"; readonly dataset?: string }
  | { readonly kind: "gt"; readonly dataset?: string }
  | { readonly kind: "coverage"; readonly dataset?: string }
  | { readonly kind: "pred"; readonly set: string; readonly channel: ChannelName }
  | { readonly kind: "polygons"; readonly set: string }
  | { readonly kind: "corners"; readonly set: string }
  | { readonly kind: "diff"; readonly a: LayerSpec; readonly b: LayerSpec };

export interface PaneLayer {
  readonly spec: LayerSpec;
  readonly visible: boolean;
  readonly opacity: number;
}

export function layerKey(s: LayerSpec): string {
  switch (s.kind) {
    case "pred":
      return `pred:${s.set}:${s.channel}`;
    case "polygons":
      return `polygons:${s.set}`;
    case "corners":
      return `corners:${s.set}`;
    case "imagery":
    case "gt":
    case "coverage":
      return s.dataset ? `${s.kind}@${s.dataset}` : s.kind;
    case "diff":
      return `diff:${layerKey(s.a)}|${layerKey(s.b)}`;
    default:
      return s.kind;
  }
}

export type LayerGroup = "model" | "dataset" | "map";

// the panel lists groups top-most first, matching the map's stacking
export const LAYER_GROUPS: readonly { readonly id: LayerGroup; readonly title: string }[] = [
  { id: "model", title: "Predictions" },
  { id: "dataset", title: "Labels" },
  { id: "map", title: "Map" },
];

export function layerGroup(s: LayerSpec): LayerGroup {
  if (s.kind === "pred" || s.kind === "polygons" || s.kind === "corners" || s.kind === "diff") return "model";
  return s.kind === "gt" || s.kind === "coverage" ? "dataset" : "map";
}

// predicted polygons are geometry like the ground truth, drawn the same way
export const POLYGONS_OPACITY = 0.5;
// the vertices of those polygons, a dot on each, for seeing where the outline turns
export const CORNERS_OPACITY = 1;

// layers drawn as geometry at every zoom rather than z19 rasters enlarged past it
export const isVector = (s: LayerSpec): boolean => s.kind === "gt" || s.kind === "polygons" || s.kind === "corners";

// the tiles themselves are opaque, so how strong these look by default is set here: the veil shows its stripes and the buildings
// about as strongly as the translucent tiles they replace
export const COVERAGE_OPACITY = 0.7;
export const GT_OPACITY = 0.35;

export const defaultLayers = (): PaneLayer[] => [
  { spec: { kind: "osm" }, visible: true, opacity: 1 },
  { spec: { kind: "oam" }, visible: true, opacity: 1 },
  { spec: { kind: "imagery" }, visible: false, opacity: 1 },
  { spec: { kind: "coverage" }, visible: true, opacity: COVERAGE_OPACITY },
  { spec: { kind: "gt" }, visible: true, opacity: GT_OPACITY },
];
