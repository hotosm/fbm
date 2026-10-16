import { Loader2, Minus, Plus, Search, Trash2 } from "lucide-react";

import { type LabelFilter } from "@/sources/vector";
import { useVector } from "@/state/vectorSearch";
import { IconButton, Segmented } from "@/ui/primitives";

// the marks (positives green, negatives red) and the search; they sit in the Explore bar while Search is on
export function VectorControls(): React.JSX.Element {
  const { api, positives, negatives, labels, strip, searching, error, set, clearMarks, search } = useVector();

  return (
    <>
      <Segmented<LabelFilter>
        label="Match only"
        value={labels}
        onChange={(value) => {
          set({ labels: value });
          void useVector.getState().search();
        }}
        options={[
          { id: "labeled", label: "Labeled" },
          { id: "unlabeled", label: "Non-labeled" },
          { id: "all", label: "All" },
        ]}
      />
      {error && (
        <span className="max-w-xl truncate text-xs text-red-300" title={error}>
          {error}
        </span>
      )}
      <div className="ml-auto flex items-center gap-3 text-xs tabular-nums">
        <div className="flex items-center">
          <button
            type="button"
            aria-pressed={strip === "positives"}
            title="Show the positive examples"
            onClick={() => {
              set({ strip: strip === "positives" ? "results" : "positives" });
            }}
            className="flex items-center gap-0 rounded-md px-1 py-1 text-emerald-300 hover:bg-white/10 aria-pressed:bg-emerald-500/25"
          >
            <Plus size={13} />
            {positives.length}
          </button>
          <button
            type="button"
            aria-pressed={strip === "negatives"}
            title="Show the negative examples"
            onClick={() => {
              set({ strip: strip === "negatives" ? "results" : "negatives" });
            }}
            className="flex items-center gap-0 rounded-md px-1 py-1 text-red-300 hover:bg-white/10 aria-pressed:bg-red-500/25"
          >
            <Minus size={13} />
            {negatives.length}
          </button>
        </div>
        <IconButton
          icon={Trash2}
          label="Clear the marks"
          disabled={positives.length + negatives.length === 0}
          onClick={clearMarks}
        />
        <button
          type="button"
          onClick={() => void search()}
          disabled={api === null || positives.length === 0 || searching}
          className="flex h-8 items-center gap-1.5 rounded-lg bg-[var(--color-accent)]/80 px-3 text-sm font-medium text-black hover:bg-[var(--color-accent)] disabled:opacity-40"
        >
          {searching ? <Loader2 size={14} className="animate-spin" /> : <Search size={14} />} Search
        </button>
      </div>
    </>
  );
}
