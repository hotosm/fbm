import { AlertCircle, Loader2 } from "lucide-react";
import { useEffect, useState } from "react";

import { type Task, useActivity } from "@/core/activity";
import { Panel } from "@/ui/primitives";

const SLOW_MS = 1000; // quick loads are not announced; the indicator is for the ones that leave the map looking unchanged
const ERROR_MS = 8000;
const MAX_SHOWN = 3;

function formatBytes(n: number): string {
  if (n < 1e6) return `${Math.max(1, Math.round(n / 1e3))} KB`;
  return `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;
}

function Row({ task }: { task: Task }): React.JSX.Element {
  const known = task.total !== null && task.total > 0;
  const fraction = known ? Math.min(1, task.done / task.total) : 0;
  return (
    <li className="flex flex-col gap-1">
      <div className="flex items-baseline justify-between gap-4">
        <span>{task.label}</span>
        {known && (
          <span className="text-xs text-muted tabular-nums">
            {task.done} / {task.total}
          </span>
        )}
      </div>
      <div
        role="progressbar"
        aria-label={task.label}
        {...(known ? { "aria-valuemin": 0, "aria-valuemax": task.total, "aria-valuenow": task.done } : {})}
        className="relative h-1 overflow-hidden rounded-full bg-white/15"
      >
        {known ? (
          <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${fraction * 100}%` }} />
        ) : (
          <div className="indeterminate absolute inset-y-0 w-1/3 rounded-full bg-accent" />
        )}
      </div>
    </li>
  );
}

// says what the viewer is waiting for once that has taken a second, with how far along it is where that can be known (files of an
// index, tiles of a view) and how much has been downloaded; and says so when something failed
export function LoadingIndicator(): React.JSX.Element | null {
  const tasks = useActivity((s) => s.tasks);
  const bytes = useActivity((s) => s.bytes);
  const error = useActivity((s) => s.error);
  const [now, setNow] = useState(0);
  const busy = tasks.length > 0 || error !== null;

  // the clock only runs while there is something to show or to expire
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => {
      setNow(Date.now());
    }, 250);
    return () => {
      clearInterval(timer);
    };
  }, [busy]);

  const slow = tasks.filter((t) => now - t.startedAt > SLOW_MS).slice(0, MAX_SHOWN);
  const failed = error !== null && now - error.at < ERROR_MS ? error.message : null;
  if (slow.length === 0 && !failed) return null;

  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none absolute bottom-24 left-1/2 z-40 -translate-x-1/2"
    >
      <Panel className="flex w-72 flex-col gap-2.5 px-3.5 py-3 text-sm">
        {slow.length > 0 && (
          <>
            <div className="flex items-center gap-2 text-muted">
              <Loader2 size={14} className="animate-spin" />
              <span className="text-xs">Downloading{bytes > 0 ? ` · ${formatBytes(bytes)} so far` : ""}</span>
            </div>
            <ul className="flex flex-col gap-2.5">
              {slow.map((t) => (
                <Row key={t.id} task={t} />
              ))}
            </ul>
          </>
        )}
        {failed && (
          <p className="flex items-start gap-2 text-xs text-red-400">
            <AlertCircle size={14} className="mt-0.5 shrink-0" />
            <span className="break-words">{failed}</span>
          </p>
        )}
      </Panel>
    </div>
  );
}
