import { strength } from "@/core/types";
import { signOut } from "@/state/auth";
import { useEditor } from "@/state/editor";
import { accepted } from "@/state/hub";

const KEYS: [string, string][] = [
  ["V / N / R", "select · polygon · rectangle"],
  ["drag a label", "move it"],
  ["corners / top dot", "resize / rotate (shift: keep proportions / snap)"],
  ["double-click, E", "edit points; drag a point, drag a midpoint to add one, alt-click to remove"],
  ["F", "fit the selected label onto the model's building"],
  ["S", "auto-shift all labels (done when a new tile opens)"],
  ["arrows", "pan the view (shift: further)"],
  ["Delete", "remove the selected label"],
  ["A", "keep the selected label as it is"],
  ["wheel / space-drag", "zoom / pan"],
  ["hold H", "hide the labels"],
  ["O / P / B", "model's buildings / probability / buttons"],
  ["D", "sharper drone imagery, where the project has it"],
  ["Ctrl+Z / Ctrl+Shift+Z", "undo / redo"],
  ["Ctrl+Enter", "submit and open the next tile of the batch"],
];

export function Sidebar(): React.JSX.Element {
  const s = useEditor();
  const { meta, repo, batch } = s;
  const keys = new Map(meta?.tiles.map((t) => [t.rank, t.key]));
  const decided = batch?.ranks.filter((r) => s.decisions[r]).length ?? 0;
  const counts = { weak: 0, unsure: 0, strong: 0 };
  for (const l of s.labels) if (l.status === "original") counts[strength(l.signal)]++;
  const changed = s.labels.filter((l) => l.status !== "original").length;

  return (
    <aside className="flex w-80 shrink-0 flex-col gap-4 overflow-y-auto border-l border-line bg-surface p-4 text-sm">
      {meta && repo && (
        <section className="shrink-0">
          <div className="flex items-baseline justify-between">
            <h2 className="font-semibold">Golden set</h2>
            <span className="text-muted">
              {accepted(repo)} / {meta.n} accepted
            </span>
          </div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full bg-green-500"
              style={{ width: `${Math.min(100, (100 * accepted(repo)) / meta.n)}%` }}
            />
          </div>
          <div className="mt-1 text-xs text-muted">
            {Object.values(repo.reviewed).length - accepted(repo)} rejected · {meta.dataset}
          </div>
          {batch && (
            <div className="text-xs text-muted">
              batch #{batch.id}: {decided}/{batch.ranks.length} decided
            </div>
          )}
          <div className="text-xs text-muted">
            {s.user} ·{" "}
            <button type="button" className="underline hover:text-ink" onClick={signOut}>
              sign out
            </button>
          </div>
        </section>
      )}

      {s.tile && (
        <section className="shrink-0 space-y-1">
          <div className="font-mono text-xs text-muted">
            #{s.tile.rank} · {s.tile.key}
          </div>
          <div>{s.tile.stratum}</div>
          <div className="flex gap-3 text-xs">
            <span className="text-red-400">{counts.weak} no signal</span>
            <span className="text-amber-400">{counts.unsure} unsure</span>
            <span className="text-green-400">{counts.strong} strong</span>
            <span className="text-sky-400">{changed} reviewed</span>
          </div>
          {s.tile.status && (
            <div className="text-xs text-muted">already {s.tile.status}: submitting again replaces it</div>
          )}
          <textarea
            className="mt-2 h-16 w-full resize-none rounded-lg border border-line bg-black/30 p-2 text-xs"
            placeholder="note (optional)"
            value={s.note}
            onChange={(e) => {
              s.set({ note: e.target.value });
            }}
          />
        </section>
      )}

      {s.message && <div className="shrink-0 rounded-lg bg-white/5 p-2 text-xs">{s.message}</div>}

      {batch && (
        <section className="shrink-0">
          <h3 className="mb-1 text-xs font-semibold text-muted">Batch</h3>
          <ol className="space-y-0.5 font-mono text-xs">
            {batch.ranks.map((rank) => {
              const status = s.decisions[rank]?.status;
              return (
                <li key={rank}>
                  <button
                    type="button"
                    className={`flex w-full justify-between rounded px-1.5 py-0.5 text-left hover:bg-white/10 ${rank === s.tile?.rank ? "bg-white/15" : ""}`}
                    onClick={() => void s.open(rank)}
                  >
                    <span>
                      #{rank} {keys.get(rank)}
                    </span>
                    <span
                      className={
                        status === "accepted" ? "text-green-400" : status === "rejected" ? "text-red-400" : "text-muted"
                      }
                    >
                      {status ?? "next"}
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
        </section>
      )}

      <section className="shrink-0">
        <h3 className="mb-1 text-xs font-semibold text-muted">Colours</h3>
        <ul className="space-y-0.5 text-xs">
          <li>
            <Swatch c="#ef4444" /> the model sees almost nothing: × removes it
          </li>
          <li>
            <Swatch c="#f59e0b" /> the model is unsure
          </li>
          <li>
            <Swatch c="#22c55e" /> the model sees a building: ✓ keeps it, ✎ modifies it
          </li>
          <li>
            <Swatch c="#38bdf8" /> changed or drawn by you
          </li>
          <li>
            <Swatch c="#22d3ee" dashed /> the model&apos;s buildings; + adds one with no label
          </li>
        </ul>
      </section>

      <section className="shrink-0">
        <h3 className="mb-1 text-xs font-semibold text-muted">Keys</h3>
        <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 text-xs">
          {KEYS.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="font-mono text-ink">{k}</dt>
              <dd className="text-muted">{v}</dd>
            </div>
          ))}
        </dl>
      </section>
    </aside>
  );
}

function Swatch({ c, dashed = false }: { readonly c: string; readonly dashed?: boolean }): React.JSX.Element {
  return (
    <span
      className="mr-1 inline-block size-2.5 rounded-sm align-middle"
      style={dashed ? { border: `1.5px dashed ${c}` } : { background: c }}
    />
  );
}
