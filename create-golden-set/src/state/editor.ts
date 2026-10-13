import { create } from "zustand";

import { type Pt, type Rings, translate } from "@/core/geometry";
import { type Label, type LabelStatus, type Predicted, type QueueState, type TilePayload } from "@/core/types";

import { api, Conflict } from "./api";
import { loadTile, preloadAfter } from "./preload";

export type Tool = "select" | "polygon" | "rect";

export interface View {
  readonly x: number;
  readonly y: number;
  readonly w: number; // the view is square: w x w tile pixels
}

export const MARGIN = 4; // tile px of the neighbouring tiles shown around the tile: the tile fills almost all the view
export const HOME: View = { x: -MARGIN, y: -MARGIN, w: 256 + 2 * MARGIN };
const HISTORY = 200;

interface EditorState {
  queue: QueueState | null;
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
  open: (rank: number) => Promise<void>;
  hold: () => Promise<void>;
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
  nudge: (dx: number, dy: number) => void;
  autoShift: () => Promise<void>;
  fit: (id: string) => Promise<void>;
  submit: (status: "accepted" | "rejected") => Promise<void>;
}

let nextId = 0;
const newId = (): string => `l${nextId++}`;

// an edited label is the reviewer's: it is no longer the original, nor a confirmed one
const touched = (l: Label): LabelStatus => (l.status === "drawn" ? "drawn" : "edited");

export const useEditor = create<EditorState>((set, get) => ({
  queue: null,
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
    const { rank, state } = await api.pop();
    set({ queue: state });
    if (rank !== null) await get().open(rank);
    else get().say(`done: ${state.accepted} tiles accepted`);
  },

  open: async (rank) => {
    set({ busy: true, message: null });
    try {
      const tile = await loadTile(rank);
      set({
        tile,
        labels: tile.labels.map((l) => ({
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
      const queue = get().queue;
      if (queue) preloadAfter(queue, rank);
      await get().hold();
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

  // the selected label, or every label when none is selected; moving all of them is no edit of any one
  nudge: (dx, dy) => {
    const { selected, labels } = get();
    get().setLabels(
      labels.map((l) =>
        selected === null
          ? { ...l, rings: translate(l.rings, dx, dy) }
          : l.id === selected
            ? { ...l, rings: translate(l.rings, dx, dy), status: touched(l) }
            : l,
      ),
    );
  },

  autoShift: async () => {
    const { tile, labels } = get();
    if (!tile || labels.length === 0) return;
    set({ busy: true });
    try {
      const s = await api.shift(tile.key, labels);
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

  fit: async (id) => {
    const { tile, labels } = get();
    const label = labels.find((l) => l.id === id);
    if (!tile || !label) return;
    try {
      const s = await api.fit(tile.key, label);
      if (s.dx === 0 && s.dy === 0) {
        get().say(s.iou_before === null ? "no predicted building near this label" : "no better fit for this label");
        return;
      }
      get().update(id, translate(label.rings, s.dx, s.dy));
      get().say(`fitted the label: IoU ${(s.iou_before ?? 0).toFixed(2)} → ${(s.iou_after ?? 0).toFixed(2)}`);
    } catch (e) {
      get().say(String(e));
    }
  },

  hold: async () => {
    const tile = get().tile;
    if (!tile) return;
    try {
      await api.hold(tile.rank);
    } catch (e) {
      if (!(e instanceof Conflict)) throw e;
      set({ queue: e.state });
      get().say(`someone else has tile #${tile.rank} open: what you do here can't be submitted`);
    }
  },

  submit: async (status) => {
    const { tile, labels, note } = get();
    if (!tile) return;
    set({ busy: true });
    try {
      const { rank, state } = await api.submit(tile.rank, status, labels, note);
      set({ queue: state });
      if (rank !== null) await get().open(rank);
      else get().say(`done: ${state.accepted} tiles accepted`);
    } catch (e) {
      if (e instanceof Conflict) {
        set({ queue: e.state });
        get().say(
          `not saved: tile #${tile.rank} went to someone else while it was left idle; click the tile marked next in the queue`,
        );
      } else get().say(String(e));
    } finally {
      set({ busy: false });
    }
  },
}));
