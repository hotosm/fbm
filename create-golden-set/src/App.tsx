import { useEffect } from "react";

import { Canvas } from "@/editor/Canvas";
import { Sidebar } from "@/editor/Sidebar";
import { Toolbar } from "@/editor/Toolbar";
import { logIn } from "@/state/auth";
import { useEditor } from "@/state/editor";

export function App(): React.JSX.Element {
  const init = useEditor((s) => s.init);
  const busy = useEditor((s) => s.busy);
  const signedOut = useEditor((s) => s.signedOut);

  useEffect(() => {
    void init();
  }, [init]);
  useShortcuts();

  if (signedOut)
    return (
      <div className="grid h-full place-items-center">
        <button
          type="button"
          className="rounded-lg bg-white/10 px-4 py-2 text-sm text-ink hover:bg-white/20"
          onClick={() => void logIn()}
        >
          Sign in with Hugging Face
        </button>
      </div>
    );

  return (
    <div className="flex h-full flex-col">
      <Toolbar />
      <div className="flex min-h-0 flex-1">
        <Canvas />
        <Sidebar />
      </div>
      {busy && (
        <div className="pointer-events-none fixed top-14 left-1/2 -translate-x-1/2 text-xs text-muted">working…</div>
      )}
    </div>
  );
}

function useShortcuts(): void {
  useEffect(() => {
    const down = (e: KeyboardEvent): void => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      const s = useEditor.getState();
      const mod = e.ctrlKey || e.metaKey;
      const step = s.view.w * (e.shiftKey ? 0.3 : 0.1); // the arrows pan the view by a share of what it shows
      const arrows: Record<string, [number, number]> = {
        ArrowLeft: [-step, 0],
        ArrowRight: [step, 0],
        ArrowUp: [0, -step],
        ArrowDown: [0, step],
      };
      const arrow = arrows[e.key];
      if (arrow) {
        e.preventDefault();
        s.setView({ ...s.view, x: s.view.x + arrow[0], y: s.view.y + arrow[1] });
        return;
      }
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) s.redo();
        else s.undo();
        return;
      }
      if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        s.redo();
        return;
      }
      if (mod && e.key === "Enter") {
        e.preventDefault();
        void s.submit("accepted");
        return;
      }
      if (mod) return;
      switch (e.key) {
        case "Enter":
          if (s.tool === "polygon" && s.draft.length >= 3) {
            s.add([s.draft]);
            s.setDraft([]);
          }
          break;
        case "Escape":
          if (s.draft.length > 0) s.setDraft([]);
          else if (s.editing) s.edit(null);
          else if (s.tool !== "select") s.setTool("select");
          else s.select(null);
          break;
        case "Delete":
        case "Backspace":
          if (s.tool !== "select" && s.draft.length > 0) s.setDraft(s.draft.slice(0, -1));
          else if (s.selected) s.remove(s.selected);
          break;
        case "v":
          s.setTool("select");
          break;
        case "n":
          s.setTool("polygon");
          break;
        case "r":
          s.setTool("rect");
          break;
        case "e":
          s.edit(s.editing ? null : s.selected);
          break;
        case "f":
          if (s.selected) s.fit(s.selected);
          break;
        case "s":
          void s.autoShift();
          break;
        case "a":
          if (s.selected) s.setStatus(s.selected, "accepted");
          break;
        case "o":
          s.set({ showPredicted: !s.showPredicted });
          break;
        case "p":
          s.set({ showProbability: !s.showProbability });
          break;
        case "d":
          s.set({ showDrone: !s.showDrone });
          break;
        case "b":
          s.set({ showBadges: !s.showBadges });
          break;
        case "h":
          s.set({ hideLabels: true });
          break;
        default:
          return;
      }
      e.preventDefault();
    };
    const up = (e: KeyboardEvent): void => {
      if (e.key === "h") useEditor.getState().set({ hideLabels: false });
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);
}
