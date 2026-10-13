import {
  Ban,
  Check,
  CheckCheck,
  CloudUpload,
  Crosshair,
  Drone,
  Eye,
  Flame,
  Hexagon,
  Magnet,
  MousePointer2,
  MoveDiagonal,
  PencilLine,
  Redo2,
  Square,
  Tags,
  Trash2,
  Undo2,
  X,
} from "lucide-react";

import { strength } from "@/core/types";
import { useEditor } from "@/state/editor";
import { IconButton } from "@/ui/primitives";

export function Toolbar(): React.JSX.Element {
  const s = useEditor();
  const weak = s.labels.filter((l) => l.status === "original" && strength(l.signal) === "weak");
  const strong = s.labels.filter((l) => l.status === "original" && strength(l.signal) === "strong");
  const decided = s.batch?.ranks.filter((r) => s.decisions[r]).length ?? 0;

  return (
    <div className="flex flex-wrap items-center gap-1 border-b border-line bg-surface px-3 py-2">
      <IconButton
        icon={MousePointer2}
        label="Select, move, resize, rotate (V)"
        active={s.tool === "select"}
        onClick={() => {
          s.setTool("select");
        }}
      />
      <IconButton
        icon={Hexagon}
        label="Draw a polygon (N): click the points, click the first one or Enter to close"
        active={s.tool === "polygon"}
        onClick={() => {
          s.setTool("polygon");
        }}
      />
      <IconButton
        icon={Square}
        label="Draw a rectangle (R): click three of its corners in order, the fourth is filled in"
        active={s.tool === "rect"}
        onClick={() => {
          s.setTool("rect");
        }}
      />
      <Sep />
      <IconButton
        icon={PencilLine}
        label="Edit the points of the selected label (E)"
        disabled={!s.selected}
        active={!!s.editing}
        onClick={() => {
          s.edit(s.editing ? null : s.selected);
        }}
      />
      <IconButton
        icon={Magnet}
        label="Fit the selected label onto the building the model sees (F)"
        disabled={!s.selected}
        onClick={() => {
          if (s.selected) s.fit(s.selected);
        }}
      />
      <IconButton
        icon={Trash2}
        label="Remove the selected label (Delete)"
        disabled={!s.selected}
        onClick={() => {
          if (s.selected) s.remove(s.selected);
        }}
      />
      <Sep />
      <button
        type="button"
        title="Shift all labels to where the model sees the buildings, as the pipeline's align_shift does (S)"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-white/5 px-2.5 text-sm text-ink hover:bg-white/15 disabled:opacity-40"
        disabled={s.busy || s.labels.length === 0}
        onClick={() => void s.autoShift()}
      >
        <MoveDiagonal size={15} /> Auto-shift all
      </button>
      <button
        type="button"
        title="Keep every green label as it is"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-white/5 px-2.5 text-sm text-ink hover:bg-white/15 disabled:opacity-40"
        disabled={strong.length === 0}
        onClick={() => {
          s.setLabels(s.labels.map((l) => (strong.includes(l) ? { ...l, status: "accepted" } : l)));
        }}
      >
        <CheckCheck size={15} className="text-green-400" /> Keep green ({strong.length})
      </button>
      <button
        type="button"
        title="Remove every red label"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-white/5 px-2.5 text-sm text-ink hover:bg-white/15 disabled:opacity-40"
        disabled={weak.length === 0}
        onClick={() => {
          s.setLabels(s.labels.filter((l) => !weak.includes(l)));
        }}
      >
        <X size={15} className="text-red-400" /> Remove red ({weak.length})
      </button>
      <Sep />
      <IconButton icon={Undo2} label="Undo (Ctrl+Z)" disabled={s.past.length === 0} onClick={s.undo} />
      <IconButton icon={Redo2} label="Redo (Ctrl+Shift+Z)" disabled={s.future.length === 0} onClick={s.redo} />
      <Sep />
      <IconButton
        icon={Crosshair}
        label="Model's buildings (O)"
        active={s.showPredicted}
        onClick={() => {
          s.set({ showPredicted: !s.showPredicted });
        }}
      />
      <IconButton
        icon={Flame}
        label="Model's building probability (P)"
        active={s.showProbability}
        onClick={() => {
          s.set({ showProbability: !s.showProbability });
        }}
      />
      <IconButton
        icon={Drone}
        label={
          s.tile?.drone && s.tile.drone.zoom > 19
            ? `Drone imagery, ${(s.tile.drone.metres_per_px * 100).toFixed(0)} cm/px (D)`
            : "This project has no imagery sharper than the dataset's"
        }
        active={s.showDrone && (s.tile?.drone?.zoom ?? 19) > 19}
        disabled={(s.tile?.drone?.zoom ?? 19) <= 19}
        onClick={() => {
          s.set({ showDrone: !s.showDrone });
        }}
      />
      <IconButton
        icon={Tags}
        label="Buttons on the labels (B)"
        active={s.showBadges}
        onClick={() => {
          s.set({ showBadges: !s.showBadges });
        }}
      />
      <IconButton
        icon={Eye}
        label="Hold H to hide the labels"
        active={s.hideLabels}
        onPointerDown={() => {
          s.set({ hideLabels: true });
        }}
        onPointerUp={() => {
          s.set({ hideLabels: false });
        }}
        onPointerLeave={() => {
          s.set({ hideLabels: false });
        }}
      />
      <div className="flex-1" />
      <button
        type="button"
        title="Commit the decided tiles of the batch now and take a new batch; the undecided ones go back to the queue"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-white/5 px-3 text-sm text-ink hover:bg-white/15 disabled:opacity-40"
        disabled={s.busy || decided === 0}
        onClick={() => void s.commit()}
      >
        <CloudUpload size={15} /> Commit batch ({decided}/{s.batch?.ranks.length ?? 0})
      </button>
      <button
        type="button"
        title="The tile cannot be labelled (clouds, blur, no-data): leave it out of the set"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-white/5 px-3 text-sm text-red-300 hover:bg-red-500/20 disabled:opacity-40"
        disabled={s.busy || !s.tile}
        onClick={() => void s.submit("rejected")}
      >
        <Ban size={15} /> Reject tile
      </button>
      <button
        type="button"
        title="Keep these labels as the truth for this tile and open the next of the batch (Ctrl+Enter)"
        className="flex h-8 items-center gap-1.5 rounded-lg bg-green-600 px-3 text-sm font-medium text-white hover:bg-green-500 disabled:opacity-40"
        disabled={s.busy || !s.tile}
        onClick={() => void s.submit("accepted")}
      >
        <Check size={15} /> Submit
      </button>
    </div>
  );
}

function Sep(): React.JSX.Element {
  return <div className="mx-1 h-5 w-px bg-line" />;
}
