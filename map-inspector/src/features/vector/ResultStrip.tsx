import { useCallback, useEffect, useMemo, useRef } from "react";

import { type Patch, patchCentre } from "@/core/patches";
import { type ResultGroup } from "@/sources/vector";
import { useSession } from "@/state/session";
import { useVector } from "@/state/vectorSearch";

import { ResultCard } from "./ResultCard";

const GO_TO_ZOOM = 20.5;

// a marked patch as a one-patch result, so that it can be drawn by the same card
const asGroup = (p: Patch): ResultGroup => ({
  project: p.project,
  x: p.x,
  y: p.y,
  cells: [[p.row, p.col]],
  cell_scores: [1],
  best: [p.row, p.col],
  score: 1,
  logit: 0,
  mean_logit: 0,
  osm_id: 0,
  label_cover: 0,
});

// the strip under the bar: the matches of the search, or the positive or the negative examples when their counter was clicked. One card
// each, scrolling sideways (also with the mouse wheel, as in Google Earth's strip); a click on a card goes there
export function ResultStrip(): React.JSX.Element | null {
  const projects = useSession((s) => s.projects);
  const dataset = useSession((s) => s.dataset);
  const { results, strip: showing, positives, negatives, set } = useVector();
  const strip = useRef<HTMLDivElement>(null);

  const cards = useMemo(() => {
    if (showing === "positives") return positives.map((p) => ({ group: asGroup(p), tone: "positive" as const }));
    if (showing === "negatives") return negatives.map((p) => ({ group: asGroup(p), tone: "negative" as const }));
    return (results?.groups ?? []).map((group) => ({ group, tone: undefined }));
  }, [showing, positives, negatives, results]);

  // a new list (another filter, another mark, another list shown) starts at its first card
  useEffect(() => {
    strip.current?.scrollTo({ left: 0 });
  }, [results, showing]);

  const onWheel = useCallback((e: React.WheelEvent) => {
    if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && strip.current) strip.current.scrollLeft += e.deltaY;
  }, []);

  const onGoTo = useCallback(
    (group: ResultGroup, cell: readonly [number, number]) => {
      const at: Patch = { project: group.project, x: group.x, y: group.y, row: cell[0], col: cell[1] };
      const c = patchCentre(at);
      useSession.getState().selectProject(group.project, { lat: c.lat, lon: c.lon, zoom: GO_TO_ZOOM });
      set({
        focus:
          showing === "results"
            ? group.cells.map(([row, col], i) => ({
                patch: { ...at, row, col },
                score: group.cell_scores[i] ?? group.score,
              }))
            : [],
      });
    },
    [set, showing],
  );

  if (cards.length === 0) return null;
  return (
    <div
      ref={strip}
      onWheel={onWheel}
      className="z-20 flex shrink-0 snap-x gap-2 overflow-x-auto border-b border-line bg-surface-solid px-3 py-2"
    >
      {cards.map(({ group, tone }, i) => (
        <ResultCard
          key={`${showing}/${group.project}/${group.x}/${group.y}/${group.best[0]}/${group.best[1]}`}
          group={group}
          rank={i + 1}
          project={projects.find((p) => p.id === group.project)}
          dataset={dataset}
          {...(tone && { tone })}
          onGoTo={onGoTo}
        />
      ))}
    </div>
  );
}
