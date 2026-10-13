// the golden set's Hugging Face dataset repo: the baked tiles to read, and state.json and reviews/ to commit to.
// Reviewers take a batch of tiles (a claim in state.json), review it in the browser and commit it in one commit.

import { commit } from "@huggingface/hub";

import { type Batch, type Decision, type Meta, type RepoState, type TilePayload } from "@/core/types";

import { type Auth } from "./auth";

export const REPO = (import.meta.env.VITE_GOLDEN_REPO as string | undefined) ?? "LundAISociety/hot-golden-set";
const HUB = "https://huggingface.co";
const TRIES = 5; // a commit made on a stale head fails: read again and retry this often

let auth: Auth | null = null;

export function setAuth(a: Auth): void {
  auth = a;
}

const headers = (): HeadersInit => ({ Authorization: `Bearer ${auth?.token ?? ""}` });

async function get(path: string, revision = "main"): Promise<Response> {
  const res = await fetch(`${HUB}/datasets/${REPO}/resolve/${revision}/${path}`, { headers: headers() });
  if (!res.ok) throw new Error(`${path}: ${res.status} ${res.statusText}`);
  return res;
}

const readJson = async <T>(path: string, revision?: string): Promise<T> =>
  (await (await get(path, revision)).json()) as T;

export const readMeta = (): Promise<Meta> => readJson<Meta>("meta.json");
export const readTile = (rank: number): Promise<TilePayload> => readJson<TilePayload>(`tiles/${rank}.json`);

// load once per key; past `max` keys the oldest is dropped (`free` lets go of what it held)
function cached<T>(max: number, load: (key: string) => Promise<T>, free?: (v: T) => void): (key: string) => Promise<T> {
  const m = new Map<string, Promise<T>>();
  return (key) => {
    let p = m.get(key);
    if (!p) {
      p = load(key);
      m.set(key, p);
      void p.catch(() => m.delete(key)); // fetched again next time
      for (const [k, old] of m) {
        if (m.size <= max) break;
        m.delete(k);
        if (free) void old.then(free, () => undefined);
      }
    }
    return p;
  };
}

// a file of the private repo as an object URL, which an <image> can show without the token
export const asset = cached(
  300,
  async (path) => URL.createObjectURL(await (await get(path)).blob()),
  (url) => {
    URL.revokeObjectURL(url);
  },
);

// the model's probability of a building per pixel of the tile, 0-1, from the alpha of its PNG
export const probability = cached(8, async (path) => {
  const bitmap = await createImageBitmap(await (await fetch(await asset(path))).blob());
  const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
  if (!ctx) throw new Error("no canvas to read the probability");
  ctx.drawImage(bitmap, 0, 0);
  const rgba = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
  return Float32Array.from({ length: rgba.length / 4 }, (_, i) => (rgba[4 * i + 3] ?? 0) / 255);
});

async function head(): Promise<string> {
  const res = await fetch(`${HUB}/api/datasets/${REPO}/revision/main`, { headers: headers(), cache: "no-store" });
  if (!res.ok) throw new Error(`${REPO}: ${res.status} ${res.statusText}`);
  return ((await res.json()) as { sha: string }).sha;
}

async function readState(sha: string): Promise<RepoState> {
  const res = await fetch(`${HUB}/datasets/${REPO}/resolve/${sha}/state.json`, { headers: headers() });
  if (res.status === 404) return { claims: {}, reviewed: {}, next_batch: 1 }; // nothing reviewed yet
  if (!res.ok) throw new Error(`state.json: ${res.status} ${res.statusText}`);
  return (await res.json()) as RepoState;
}

// one commit of the JSON files onto `sha`; the hub refuses it (HubApiError, 412) when main has moved since
async function put(sha: string, title: string, files: Record<string, unknown>): Promise<void> {
  await commit({
    repo: { type: "dataset", name: REPO },
    accessToken: auth?.token ?? "",
    title,
    parentCommit: sha,
    operations: Object.entries(files).map(([path, v]) => ({
      operation: "addOrUpdate",
      path,
      content: new Blob([JSON.stringify(v, null, 1)], { type: "application/json" }),
    })),
  });
}

// `f` reads the head and commits onto it; when that fails (mostly: someone committed first) it runs again on the new head
async function retry<T>(f: () => Promise<T>): Promise<T> {
  for (let i = 1; ; i++) {
    try {
      return await f();
    } catch (e) {
      if (i >= TRIES) throw e;
    }
  }
}

// the claims that have not run out, but the batch `except`
function liveClaims(meta: Meta, state: RepoState, except?: number): RepoState["claims"] {
  const live = ([id, c]: [string, { at: number }]): boolean =>
    id !== String(except) && Date.now() - c.at < meta.claim_ttl_min * 60_000;
  return Object.fromEntries(Object.entries(state.claims).filter(live));
}

export const accepted = (state: RepoState): number =>
  Object.values(state.reviewed).filter((r) => r.status === "accepted").length;

// the batch this reviewer works on: theirs while the claim lasts, else the first free tiles of the queue, claimed now.
// No batch: the set has its n accepted tiles, or every tile left is reviewed or in someone's batch
export function claimBatch(meta: Meta, name: string): Promise<{ batch: Batch | null; state: RepoState }> {
  return retry(async () => {
    const sha = await head();
    const state = await readState(sha);
    const claims = liveClaims(meta, state);
    const mine = Object.entries(claims).find(([, c]) => c.by === name);
    if (mine) return { batch: { id: Number(mine[0]), ranks: mine[1].ranks }, state };
    const taken = new Set(Object.values(claims).flatMap((c) => c.ranks));
    const free = meta.tiles.map((t) => t.rank).filter((r) => !(r in state.reviewed) && !taken.has(r));
    const ranks = accepted(state) >= meta.n ? [] : free.slice(0, meta.batch);
    if (ranks.length === 0) return { batch: null, state };
    const id = state.next_batch;
    const next = { ...state, claims: { ...claims, [id]: { by: name, ranks, at: Date.now() } }, next_batch: id + 1 };
    await put(sha, `${name} takes batch ${id}`, { "state.json": next });
    return { batch: { id, ranks }, state: next };
  });
}

// commit the decided tiles of the batch (reviews/<id>.json) and release the claim: the undecided tiles go back to the
// queue. A tile someone else reviewed or took meanwhile (after the claim ran out) is left out, and returned in `dropped`
export function commitBatch(
  meta: Meta,
  batch: Batch,
  decisions: Readonly<Record<number, Decision>>,
  name: string,
): Promise<{ state: RepoState; dropped: number[] }> {
  return retry(async () => {
    const sha = await head();
    const state = await readState(sha);
    const claims = liveClaims(meta, state, batch.id);
    const taken = new Set(Object.values(claims).flatMap((c) => c.ranks));
    const decided = batch.ranks.flatMap((r) => (decisions[r] ? [[r, decisions[r]] as const] : []));
    const lost = ([r]: readonly [number, Decision]): boolean =>
      taken.has(r) || (r in state.reviewed && state.reviewed[r]?.batch !== batch.id);
    const kept = decided.filter((d) => !lost(d));
    const keys = new Map(meta.tiles.map((t) => [t.rank, t.key]));
    const review = {
      batch: batch.id,
      reviewer: name,
      submitted_at: new Date().toISOString(),
      tiles: kept.map(([rank, d]) => ({
        rank,
        key: keys.get(rank),
        status: d.status,
        note: d.note,
        reviewed_at: d.reviewed_at,
        features:
          d.status === "rejected"
            ? []
            : d.labels.map((l) => ({ osm_id: l.osm_id, rings: l.rings, status: l.status ?? "original" })),
      })),
    };
    const reviewed = Object.fromEntries(kept.map(([r, d]) => [r, { status: d.status, by: name, batch: batch.id }]));
    const next = { ...state, claims, reviewed: { ...state.reviewed, ...reviewed } };
    const files = kept.length ? { [`reviews/${batch.id}.json`]: review, "state.json": next } : { "state.json": next };
    await put(sha, `${name} reviews batch ${batch.id}`, files);
    return { state: next, dropped: decided.filter(lost).map(([r]) => r) };
  });
}

// the decisions on the batch's tiles, kept in the browser until the batch is committed
const stored = (id: number): string => `golden-set:${REPO}:batch:${id}`;

export const savedDecisions = (id: number): Record<number, Decision> =>
  JSON.parse(localStorage.getItem(stored(id)) ?? "{}") as Record<number, Decision>;

export function saveDecisions(id: number, decisions: Readonly<Record<number, Decision>>): void {
  localStorage.setItem(stored(id), JSON.stringify(decisions));
}

export function forgetDecisions(id: number): void {
  localStorage.removeItem(stored(id));
}
