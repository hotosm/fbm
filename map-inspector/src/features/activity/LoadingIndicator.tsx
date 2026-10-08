import { AlertCircle } from "lucide-react";
import { useEffect, useState } from "react";

import { useActivity } from "@/core/activity";
import { Panel } from "@/ui/primitives";

const SHOW_AFTER_MS = 200; // a load quicker than this is not worth announcing
const ERROR_MS = 8000;

// "Loading" and a bar, for loads the user just asked for with a click; moving the map loads tiles too, but quietly. The bar fills as
// the steps whose size is known complete (index files, tiles) and slides back and forth when nothing is known
export function LoadingIndicator(): React.JSX.Element | null {
  const tasks = useActivity((s) => s.tasks);
  const error = useActivity((s) => s.error);
  const [now, setNow] = useState(0);
  const busy = tasks.length > 0 || error !== null;

  // the clock only runs while there is something to show or to expire
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => {
      setNow(Date.now());
    }, 100);
    return () => {
      clearInterval(timer);
    };
  }, [busy]);

  const waiting = tasks.filter((t) => t.driven && now - t.startedAt > SHOW_AFTER_MS);
  const failed = error !== null && now - error.at < ERROR_MS ? error.message : null;
  if (waiting.length === 0 && !failed) return null;

  const measured = waiting.filter((t) => t.total !== null && t.total > 0);
  const total = measured.reduce((n, t) => n + (t.total ?? 0), 0);
  const done = measured.reduce((n, t) => n + t.done, 0);
  const known = measured.length === waiting.length && total > 0;

  return (
    <div
      role="status"
      aria-live="polite"
      className="pointer-events-none absolute bottom-24 left-1/2 z-40 -translate-x-1/2"
    >
      <Panel className="flex w-40 flex-col gap-2 px-3 py-2.5 text-xs">
        {waiting.length > 0 && (
          <>
            <span>Loading</span>
            <div
              role="progressbar"
              aria-label="Loading"
              {...(known ? { "aria-valuemin": 0, "aria-valuemax": total, "aria-valuenow": done } : {})}
              className="relative h-1 overflow-hidden rounded-full bg-white/15"
            >
              {known ? (
                <div
                  className="h-full rounded-full bg-accent transition-[width]"
                  style={{ width: `${Math.min(1, done / total) * 100}%` }}
                />
              ) : (
                <div className="indeterminate absolute inset-y-0 w-1/3 rounded-full bg-accent" />
              )}
            </div>
          </>
        )}
        {failed && (
          <p className="flex items-start gap-1.5 text-red-400">
            <AlertCircle size={13} className="mt-px shrink-0" />
            <span className="break-words">{failed}</span>
          </p>
        )}
      </Panel>
    </div>
  );
}
