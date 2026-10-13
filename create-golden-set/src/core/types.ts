import { type Rings } from "./geometry";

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
}

export interface QueueItem {
  readonly rank: number;
  readonly key: string;
  readonly stratum: string;
  readonly status: "accepted" | "rejected" | null;
  readonly held: "you" | "other" | null; // who has it open, while it is not reviewed
}

export interface QueueState {
  readonly n: number;
  readonly accepted: number;
  readonly rejected: number;
  readonly next: number | null;
  readonly ahead: readonly number[]; // the tiles popped next, which the editor loads ahead
  readonly dataset: string;
  readonly items: readonly QueueItem[];
}

// the tile the server hands this reviewer (null: the set is done), and the queue
export interface Popped {
  readonly rank: number | null;
  readonly state: QueueState;
}

export interface Shift {
  readonly dx: number;
  readonly dy: number;
  readonly iou_before: number | null;
  readonly iou_after: number | null;
  readonly signals?: readonly (number | null)[]; // the labels' signals after the shift
}
