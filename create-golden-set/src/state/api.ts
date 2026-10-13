import { type Rings } from "@/core/geometry";
import { type Label, type QueueState, type Shift, type TilePayload } from "@/core/types";

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(
    path,
    body === undefined
      ? {}
      : { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) },
  );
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
  tile: (rank: number) => call<TilePayload>(`/api/tile/${rank}`),
  // the translation of all labels that best matches the model's buildings, as the pipeline's align_shift measures it
  shift: (key: string, labels: readonly Label[]) => call<Shift>("/api/shift", { key, features: wire(labels) }),
  // the translation of one label onto the predicted building it lies on most
  fit: (key: string, label: Label) => call<Shift>("/api/fit", { key, feature: wire([label])[0] }),
  submit: (rank: number, status: "accepted" | "rejected", labels: readonly Label[], note: string) =>
    call<QueueState>("/api/submit", { rank, status, features: wire(labels), note }),
};

export const imageUrl = (key: string): string => `/api/image/${key}`;
export const probabilityUrl = (key: string): string => `/api/probability/${key}`;
