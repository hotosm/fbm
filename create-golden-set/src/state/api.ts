import { type Rings } from "@/core/geometry";
import { type Label, type Popped, type QueueState, type Shift, type TilePayload } from "@/core/types";

export interface Reviewer {
  readonly id: string; // this browser's: the server hands each id its own tile
  readonly name: string; // stored with each review
}

const STORED = "golden-set-reviewer";

// who uses this editor, asked once and kept in the browser
export function reviewer(): Reviewer {
  const stored = localStorage.getItem(STORED);
  if (stored) return JSON.parse(stored) as Reviewer;
  const id = Math.random().toString(36).slice(2) + Date.now().toString(36);
  const me = { id, name: (window.prompt("Your name, saved with your reviews:") ?? "").trim() || id };
  localStorage.setItem(STORED, JSON.stringify(me));
  return me;
}

// the tile is held by someone else; `state` is the queue as the server sees it now
export class Conflict extends Error {
  constructor(
    message: string,
    readonly state: QueueState,
  ) {
    super(message);
  }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const headers = { "X-Reviewer": reviewer().id };
  const res = await fetch(
    path,
    body === undefined
      ? { headers }
      : { method: "POST", headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify(body) },
  );
  if (res.status === 409) {
    const { error, state } = (await res.json()) as { error: string; state: QueueState };
    throw new Conflict(error, state);
  }
  if (!res.ok) throw new Error(`${path}: ${res.status} ${await res.text()}`);
  return (await res.json()) as T;
}

interface WireLabel {
  readonly osm_id: number | null;
  readonly rings: Rings;
  readonly status: string;
}

const wire = (labels: readonly Label[]): WireLabel[] =>
  labels.map((l) => ({ osm_id: l.osmId, rings: l.rings, status: l.status }));

export const api = {
  state: () => call<QueueState>("/api/state"),
  // the tile this reviewer works on: the one they hold, else the next free one of the queue, which they now hold
  pop: () => call<Popped>("/api/pop", {}),
  // keep the open tile from going back into the queue (it does after 10 minutes without this)
  hold: (rank: number) => call<{ ok: boolean }>(`/api/hold/${rank}`, {}),
  tile: (rank: number) => call<TilePayload>(`/api/tile/${rank}`),
  // the translation of all labels that best matches the model's buildings, as the pipeline's align_shift measures it
  shift: (key: string, labels: readonly Label[]) => call<Shift>("/api/shift", { key, features: wire(labels) }),
  // the translation of one label onto the predicted building it lies on most
  fit: (key: string, label: Label) => call<Shift>("/api/fit", { key, feature: wire([label])[0] }),
  submit: (rank: number, status: "accepted" | "rejected", labels: readonly Label[], note: string) =>
    call<Popped>("/api/submit", { rank, status, features: wire(labels), note, name: reviewer().name }),
};

export const imageUrl = (key: string): string => `/api/image/${key}`;
export const probabilityUrl = (key: string): string => `/api/probability/${key}`;
