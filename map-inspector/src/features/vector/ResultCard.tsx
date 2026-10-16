import { useEffect, useRef, useState } from "react";

import { GRID } from "@/core/patches";
import { type RgbaTile } from "@/core/raster";
import { oamTileUrl } from "@/sources/oam";
import { type DatasetProvider, type ProjectInfo } from "@/sources/types";
import { type ResultGroup } from "@/sources/vector";

interface Props {
  readonly group: ResultGroup;
  readonly rank: number;
  readonly project: ProjectInfo | undefined;
  readonly dataset: DatasetProvider | null;
  // for a marked example: its outline is green (positive) or red (negative) and there is no score to show
  readonly tone?: "positive" | "negative";
  readonly onGoTo: (group: ResultGroup, cell: readonly [number, number]) => void;
}

const fill = (template: string, z: number, x: number, y: number): string =>
  template.replace("{z}", String(z)).replace("{x}", String(x)).replace("{y}", String(y));

// the dataset's own tile, drawn from the decoded pixels; used when there is no sharper imagery, or the project's imagery has no tile here
function DatasetTile({ dataset, group }: { dataset: DatasetProvider; group: ResultGroup }): React.JSX.Element {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    void dataset.imagery
      .getTile({ projectId: group.project, x: group.x, y: group.y }, controller.signal)
      .then((tile) => {
        const c = canvas.current;
        if (tile?.kind !== "rgba" || !c) return;
        const t: RgbaTile = tile;
        c.width = c.height = t.size;
        c.getContext("2d")?.putImageData(new ImageData(new Uint8ClampedArray(t.data), t.size, t.size), 0, 0);
      });
    return () => {
      controller.abort();
    };
  }, [dataset, group.project, group.x, group.y]);
  return <canvas ref={canvas} className="absolute inset-0 size-full" />;
}

// the card shows half the tile's height, all of its width: the 16 rows around the best patch (the window is clamped to the tile, so the
// patch is always in it)
const WINDOW_ROWS = GRID / 2;
const windowStart = (row: number): number => Math.min(Math.max(row + 0.5 - WINDOW_ROWS / 2, 0), GRID - WINDOW_ROWS);

// the colour of a patch's outline: an example is green or red, a match is yellow for the best patch and blue for the rest
const outline = (tone: Props["tone"], best: boolean): string =>
  tone === "positive"
    ? "border-2 border-emerald-400"
    : tone === "negative"
      ? "border-2 border-red-500"
      : best
        ? "border-2 border-yellow-300"
        : "border border-cyan-300/80";

// one result: the half of the tile (by height) around the best patch, with the matching patches outlined (the best one bold) and its score. Clicking
// the picture goes there
export function ResultCard({ group, rank, project, dataset, tone, onGoTo }: Props): React.JSX.Element {
  const [failed, setFailed] = useState(false);
  const template = project?.imageryUrl ? oamTileUrl(project.imageryUrl) : undefined;
  const useProject = template !== undefined && !failed;
  const best = group.best;
  // the whole tile is drawn as wide as the card, so twice as high, and shifted up so that the window is what shows
  const top = (windowStart(best[0]) / WINDOW_ROWS) * 100;

  return (
    <article className="group relative aspect-[2/1] w-56 shrink-0 snap-start overflow-hidden rounded-xl border border-line bg-black">
      <div className="absolute" style={{ width: "100%", height: "200%", top: `-${top}%` }}>
        {useProject && template ? (
          // z20 is twice as sharp as the dataset's z19 tile: its four quarters side by side
          <div className="absolute inset-0 grid grid-cols-2 grid-rows-2">
            {[0, 1, 2, 3].map((i) => (
              <img
                key={i}
                alt=""
                loading="lazy"
                src={fill(template, 20, group.x * 2 + (i % 2), group.y * 2 + Math.floor(i / 2))}
                onError={() => {
                  setFailed(true);
                }}
                className="size-full object-cover"
              />
            ))}
          </div>
        ) : (
          dataset && <DatasetTile dataset={dataset} group={group} />
        )}
        {group.cells.map(([r, c]) => (
          <div
            key={`${r}:${c}`}
            style={{
              left: `${(c / GRID) * 100}%`,
              top: `${(r / GRID) * 100}%`,
              width: `${100 / GRID}%`,
              height: `${100 / GRID}%`,
            }}
            className={`pointer-events-none absolute box-border ${outline(tone, r === best[0] && c === best[1])}`}
          />
        ))}
      </div>
      <button
        type="button"
        aria-label={`Go to match ${rank}`}
        onClick={() => {
          onGoTo(group, best);
        }}
        className="absolute inset-0 cursor-pointer"
      />
      {tone === undefined && (
        <span
          className="pointer-events-none absolute left-1.5 top-1.5 rounded bg-black/70 px-1.5 py-0.5 text-xs font-medium tabular-nums"
          title={`logit ${group.logit.toFixed(2)}, mean ${group.mean_logit.toFixed(2)}`}
        >
          #{rank} · {(group.score * 100).toFixed(0)}%
        </span>
      )}
    </article>
  );
}
