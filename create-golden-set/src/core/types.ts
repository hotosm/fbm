import { type Rings } from "./geometry";
import { type Consts } from "./match";

// what the reviewer did with a label: nothing yet, confirmed it, changed it, or drew it
export type LabelStatus = "original" | "accepted" | "edited" | "drawn";

export interface Label {
  readonly id: string;
  readonly osmId: number | null;
  readonly rings: Rings;
  readonly signal: number | null; // the model's mean building probability over the label's pixels on the tile, when loaded
  readonly status: LabelStatus;
}

export interface Predicted {
  readonly rings: Rings;
  readonly onTile: boolean;
}

// a label's signal below WEAK: the model sees almost nothing there; above STRONG: it clearly sees a building
export const WEAK = 0.25;
export const STRONG = 0.6;

export type Strength = "weak" | "unsure" | "strong";

export function strength(signal: number | null): Strength {
  if (signal === null) return "unsure";
  return signal < WEAK ? "weak" : signal >= STRONG ? "strong" : "unsure";
}

export interface TilePayload {
  readonly key: string;
  readonly rank: number;
  readonly stratum: string;
  readonly status: "accepted" | "rejected" | null;
  readonly note: string;
  readonly size: number;
  readonly metres_per_px: readonly [number, number];
  // the project's own (mostly drone) imagery as titiler tiles, at the zoom where it stops gaining detail (19: none sharper)
  readonly drone: { readonly url: string; readonly zoom: number; readonly metres_per_px: number } | null;
  readonly labels: readonly {
    readonly osm_id: number | null;
    readonly rings: Rings;
    readonly signal: number | null;
    readonly status?: LabelStatus;
  }[];
  readonly predicted: readonly { readonly rings: Rings; readonly on_tile: boolean }[];
  readonly neighbours: readonly (readonly [number, number])[];
  readonly images: Readonly<Record<string, string>>; // "dx,dy" -> the repo path of that tile's image ("0,0": this one)
  readonly probability: string; // the repo path of the model's probability: white, alpha = probability
  readonly predicted_raw: readonly Rings[]; // the model's buildings as it found them, which shift and fit match
}

// the repo's meta.json: the baked tiles in queue order, and the constants of the review
export interface Meta extends Consts {
  readonly dataset: string;
  readonly predictions: string;
  readonly n: number; // accepted tiles the set needs
  readonly batch: number;
  readonly claim_ttl_min: number;
  readonly tiles: readonly { readonly rank: number; readonly key: string; readonly stratum: string }[];
}

export type Decided = "accepted" | "rejected";

// the repo's state.json: who reviews which batch, and which tiles are reviewed
export interface RepoState {
  readonly claims: Readonly<
    Record<string, { readonly by: string; readonly ranks: readonly number[]; readonly at: number }>
  >;
  readonly reviewed: Readonly<
    Record<string, { readonly status: Decided; readonly by: string; readonly batch: number | null }>
  >;
  readonly next_batch: number;
}

export interface Batch {
  readonly id: number;
  readonly ranks: readonly number[];
}

// what the reviewer decided for a tile of the batch, kept in the browser until the batch is committed
export interface Decision {
  readonly status: Decided;
  readonly note: string;
  readonly labels: TilePayload["labels"];
  readonly reviewed_at: string;
}

export interface Shift {
  readonly dx: number;
  readonly dy: number;
  readonly iou_before: number | null;
  readonly iou_after: number | null;
  readonly signals?: readonly (number | null)[]; // the labels' signals after the shift
}
