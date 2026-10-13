import { create } from "zustand";

import { type Pt, type Rings, translate } from "@/core/geometry";
import { fit, shift } from "@/core/match";
import {
  type Batch,
  type Decided,
  type Decision,
  type Label,
  type LabelStatus,
  type Meta,
  type Predicted,
  type RepoState,
  type TilePayload,
} from "@/core/types";

import { signIn } from "./auth";
import {
  accepted,
  claimBatch,
  commitBatch,
  forgetDecisions,
  probability,
  readMeta,
  savedDecisions,
  saveDecisions,
  setAuth,
} from "./hub";
import { loadTile, preload } from "./preload";

export type Tool = "select" | "polygon" | "rect";

export interface View {
  readonly x: number;
  readonly y: number;
  readonly w: number; // the view is square: w x w tile pixels
}

export const MARGIN = 4; // tile px of the neighbouring tiles shown around the tile: the tile fills almost all the view
export const HOME: View = { x: -MARGIN, y: -MARGIN, w: 256 + 2 * MARGIN };
const HISTORY = 200;
const AHEAD = 2; // tiles loaded ahead of the one being reviewed

interface EditorState {
  user: string | null;
  signedOut: boolean;
  meta: Meta | null;
  repo: RepoState | null; // state.json as last read or committed
  batch: Batch | null;
  decisions: Readonly<Record<number, Decision>>; // on the batch's tiles, not committed yet
  tile: TilePayload | null;
  labels: readonly Label[];
  predicted: readonly Predicted[];
  selected: string | null;
  editing: string | null; // the label whose points are being edited
  tool: Tool;
  draft: readonly Pt[]; // the points of the polygon being drawn
  past: (readonly Label[])[];
  future: (readonly Label[])[];
  view: View;
  showPredicted: boolean;
  showProbability: boolean;
  showDrone: boolean;
  showBadges: boolean;
  hideLabels: boolean;
  note: string;
  message: string | null;
  busy: boolean;

  init: () => Promise<void>;
  claim: () => Promise<void>;
  open: (rank: number) => Promise<void>;
  // replace the labels; `record` puts the old ones on the undo stack (a drag records once, when it starts)
  setLabels: (labels: readonly Label[], record?: boolean) => void;
  record: () => void;
  undo: () => void;
  redo: () => void;
  update: (id: string, rings: Rings, record?: boolean) => void;
  setStatus: (id: string, status: LabelStatus) => void;
  remove: (id: string) => void;
  add: (rings: Rings) => void;
  select: (id: string | null) => void;
  edit: (id: string | null) => void;
  setTool: (tool: Tool) => void;
  setDraft: (draft: readonly Pt[]) => void;
  setView: (view: View) => void;
  set: (
    patch: Partial<
      Pick<EditorState, "showPredicted" | "showProbability" | "showDrone" | "showBadges" | "hideLabels" | "note">
    >,
  ) => void;
  say: (message: string | null) => void;
  autoShift: () => Promise<void>;
  fit: (id: string) => void;
  submit: (status: Decided) => Promise<void>;
  commit: () => Promise<void>;
}

let nextId = 0;
const newId = (): string => `l${nextId++}`;

// an edited label is the reviewer's: it is no longer the original, nor a confirmed one
const touched = (l: Label): LabelStatus => (l.status === "drawn" ? "drawn" : "edited");

let started = false; // React's strict mode starts the app twice in development

export const useEditor = create<EditorState>((set, get) => ({
  user: null,
  signedOut: false,
  meta: null,
  repo: null,
  batch: null,
  decisions: {},
  tile: null,
  labels: [],
  predicted: [],
  selected: null,
  editing: null,
  tool: "select",
  draft: [],
  past: [],
  future: [],
  view: HOME,
  showPredicted: true,
  showProbability: false,
  showDrone: true,
  showBadges: true,
  hideLabels: false,
  note: "",
  message: null,
  busy: false,

  init: async () => {
    if (started) return;
    started = true;
    try {
      const auth = await signIn();
      if (!auth) {
        set({ signedOut: true });
        return;
      }
      setAuth(auth);
      set({ user: auth.name, meta: await readMeta() });
      await get().claim();
    } catch (e) {
      get().say(String(e));
    }
  },

  // take a batch (this reviewer's, else the next free tiles) and open its first undecided tile
  claim: async () => {
    const { meta, user } = get();
    if (!meta || !user) return;
    let claimed;
    try {
      claimed = await claimBatch(meta, user);
    } catch (e) {
      get().say(`no batch taken: ${String(e)}`);
      return;
    }
    const { batch, state } = claimed;
    const decisions = batch ? savedDecisions(batch.id) : {};
    set({ repo: state, batch, decisions, tile: batch ? get().tile : null });
    if (batch) await get().open(batch.ranks.find((r) => !decisions[r]) ?? batch.ranks[0] ?? 0);
    else if (accepted(state) >= meta.n) get().say(`done: ${accepted(state)} tiles accepted`);
    else get().say("no tiles left to take: the rest are in other reviewers' batches");
  },

  open: async (rank) => {
    set({ busy: true, message: null });
    try {
      const payload = await loadTile(rank);
      const { batch, decisions } = get();
      const decision = decisions[rank]; // decided before: opens as the reviewer left it
      const tile = decision ? { ...payload, status: decision.status, note: decision.note } : payload;
      set({
        tile,
        labels: (decision?.labels ?? tile.labels).map((l) => ({
          id: newId(),
          osmId: l.osm_id,
          rings: l.rings,
          signal: l.signal,
          status: l.status ?? "original",
        })),
        predicted: tile.predicted.map((p) => ({ rings: p.rings, onTile: p.on_tile })),
        selected: null,
        editing: null,
        draft: [],
        past: [],
        future: [],
        view: HOME,
        note: tile.note,
      });
      preload((batch?.ranks ?? []).filter((r) => r !== rank && !decisions[r]).slice(0, AHEAD));
      if (tile.status === null) await get().autoShift(); // a tile not reviewed yet opens with its labels aligned to the model (undo restores them)
    } catch (e) {
      set({ message: String(e) });
    } finally {
      set({ busy: false });
    }
  },

  setLabels: (labels, record = true) => {
    if (record) get().record();
    set({ labels });
  },
  record: () => {
    set((s) => ({ past: [...s.past.slice(-HISTORY), s.labels], future: [] }));
  },
  undo: () => {
    const { past, labels, future } = get();
    const prev = past.at(-1);
    if (!prev) return;
    set({ labels: prev, past: past.slice(0, -1), future: [labels, ...future], editing: null });
  },
  redo: () => {
    const { past, labels, future } = get();
    const [next, ...rest] = future;
    if (!next) return;
    set({ labels: next, past: [...past, labels], future: rest, editing: null });
  },

  update: (id, rings, record = true) => {
    get().setLabels(
      get().labels.map((l) => (l.id === id ? { ...l, rings, status: touched(l) } : l)),
      record,
    );
  },
  setStatus: (id, status) => {
    get().setLabels(get().labels.map((l) => (l.id === id ? { ...l, status } : l)));
  },
  remove: (id) => {
    const { selected, editing } = get();
    get().setLabels(get().labels.filter((l) => l.id !== id));
    set({ selected: selected === id ? null : selected, editing: editing === id ? null : editing });
  },
  add: (rings) => {
    const id = newId();
    get().setLabels([...get().labels, { id, osmId: null, rings, signal: null, status: "drawn" }]);
    set({ selected: id });
  },
  select: (id) => {
    set((s) => ({ selected: id, editing: s.editing === id ? id : null }));
  },
  edit: (id) => {
    set({ editing: id, selected: id, tool: "select" });
  },
  setTool: (tool) => {
    set({ tool, draft: [], editing: null, selected: tool === "select" ? get().selected : null });
  },
  setDraft: (draft) => {
    set({ draft });
  },
  setView: (view) => {
    set({ view });
  },
  set: (patch) => {
    set(patch);
  },
  say: (message) => {
    set({ message });
  },

  autoShift: async () => {
    const { tile, labels, meta } = get();
    if (!tile || !meta || labels.length === 0) return;
    set({ busy: true });
    try {
      const prob = await probability(tile.probability);
      const s = shift(
        labels.map((l) => l.rings),
        tile.predicted_raw,
        tile.metres_per_px,
        meta,
        prob,
      );
      if (s.iou_before === null) {
        get().say("no building in the labels or the model's view: nothing to align");
      } else if (s.dx === 0 && s.dy === 0) {
        get().say(`already aligned (IoU ${s.iou_before.toFixed(2)})`);
      } else {
        get().setLabels(
          get().labels.map((l, i) => ({
            ...l,
            rings: translate(l.rings, s.dx, s.dy),
            signal: s.signals?.[i] ?? l.signal,
          })),
        );
        const [mx, my] = tile.metres_per_px;
        get().say(
          `moved all labels ${(s.dx * mx).toFixed(1)} m ${s.dx >= 0 ? "east" : "west"}, ${Math.abs(s.dy * my).toFixed(1)} m ${s.dy >= 0 ? "south" : "north"}: IoU ${s.iou_before.toFixed(2)} → ${(s.iou_after ?? 0).toFixed(2)}`,
        );
      }
    } catch (e) {
      get().say(String(e));
    } finally {
      set({ busy: false });
    }
  },

  fit: (id) => {
    const { tile, labels, meta } = get();
    const label = labels.find((l) => l.id === id);
    if (!tile || !meta || !label) return;
    const s = fit(label.rings, tile.predicted_raw, tile.metres_per_px, meta);
    if (s.dx === 0 && s.dy === 0) {
      get().say(s.iou_before === null ? "no predicted building near this label" : "no better fit for this label");
      return;
    }
    get().update(id, translate(label.rings, s.dx, s.dy));
    get().say(`fitted the label: IoU ${(s.iou_before ?? 0).toFixed(2)} → ${(s.iou_after ?? 0).toFixed(2)}`);
  },

  // keep the decision on the tile in the browser and open the next undecided tile; the last one commits the batch
  submit: async (status) => {
    const { tile, labels, note, batch } = get();
    if (!tile || !batch) return;
    const decision: Decision = {
      status,
      note,
      labels: labels.map((l) => ({ osm_id: l.osmId, rings: l.rings, signal: l.signal, status: l.status })),
      reviewed_at: new Date().toISOString(),
    };
    const decisions = { ...get().decisions, [tile.rank]: decision };
    saveDecisions(batch.id, decisions);
    set({ decisions });
    const next = batch.ranks.find((r) => !decisions[r]);
    if (next === undefined) await get().commit();
    else await get().open(next);
  },

  // commit the decided tiles of the batch, then take the next batch
  commit: async () => {
    const { meta, batch, decisions, user } = get();
    if (!meta || !batch || !user) return;
    set({ busy: true });
    let dropped: number[];
    try {
      dropped = (await commitBatch(meta, batch, decisions, user)).dropped;
      forgetDecisions(batch.id);
    } catch (e) {
      get().say(`not committed: ${String(e)}`);
      return;
    } finally {
      set({ busy: false });
    }
    await get().claim();
    if (dropped.length)
      get().say(
        `batch #${batch.id} committed without ${dropped.map((r) => `#${r}`).join(", ")}: your batch ran out and someone else took them`,
      );
  },
}));
