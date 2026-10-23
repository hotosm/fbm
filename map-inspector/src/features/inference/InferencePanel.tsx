import { ChevronDown, ChevronUp, Download, Eye, EyeOff, FileJson } from "lucide-react";
import { useMemo, useState } from "react";

import { busyMs, configLabel, median, RUST_WORKERS } from "@/core/inference";

import { engine } from "./engine";
import { type TileRecord, useInference } from "./store";

const STAGES = [
  ["fetchMs", "fetch"],
  ["modelMs", "model"],
  ["instancesMs", "inst."],
  ["polygonsMs", "poly."],
  ["totalMs", "total"],
  ["wallMs", "wall"],
] as const satisfies readonly (readonly [keyof TileRecord, string])[];

const ms = (v: number | null | undefined): string => (v === null || v === undefined ? "–" : v.toFixed(0));
const rate = (v: number | null): string => (v === null ? "–" : v < 10 ? v.toFixed(2) : v.toFixed(1));

function download(name: string, data: unknown): void {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

// the steps of a tile, as the workers see them: the model (one session, one tile at a time), the postprocessing (RUST_WORKERS in turn)
// and the whole, fetching and waiting included
const STEPS = [
  ["inference", "inference", "the model's session.run; one at a time, so tiles / its summed time"],
  [
    "post",
    "post-proc",
    `Rust instances + polygons; ${RUST_WORKERS} workers in turn, so ${RUST_WORKERS} x tiles / their summed time`,
  ],
  [
    "total",
    "total",
    "tiles done / the time any of them was in flight (fetch, waiting and both steps): what the layer actually got",
  ],
] as const;
type Step = (typeof STEPS)[number][0];

export interface StatRow {
  readonly layer: string;
  readonly tiles: number;
  readonly perSecond: Readonly<Record<Step, number | null>>;
  readonly medianMs: Readonly<Record<Step, number | null>>;
  readonly median: Readonly<Record<string, number | null>>;
  readonly last: Readonly<Record<string, number>>;
}

const perSecond = (tiles: number, ms: number): number | null => (ms > 0 ? (tiles * 1000) / ms : null);
const sum = (xs: readonly number[]): number => xs.reduce((a, b) => a + b, 0);

// per layer (configuration x imagery), over the tiles that had imagery: tiles/s of each step, and the median and the last of every stage
// in ms per tile
export function stats(records: readonly TileRecord[]): StatRow[] {
  const by = new Map<string, TileRecord[]>();
  for (const r of records) if (!r.empty) by.set(r.layer, [...(by.get(r.layer) ?? []), r]);
  return [...by].map(([layer, rs]) => {
    const post = rs.map((r) => r.instancesMs + r.polygonsMs);
    return {
      layer,
      tiles: rs.length,
      perSecond: {
        inference: perSecond(rs.length, sum(rs.map((r) => r.modelMs))),
        post: perSecond(rs.length * RUST_WORKERS, sum(post)),
        total: perSecond(rs.length, busyMs(rs.map((r) => [r.startMs, r.endMs]))),
      },
      medianMs: {
        inference: median(rs.map((r) => r.modelMs)),
        post: median(post),
        total: median(rs.map((r) => r.wallMs)),
      },
      median: Object.fromEntries(STAGES.map(([k]) => [k, median(rs.map((r) => r[k]))])),
      last: Object.fromEntries(STAGES.map(([k]) => [k, rs.at(-1)?.[k] ?? 0])),
    };
  });
}

// bottom left over the map: what is happening, a layer per configuration that has results, and the timings. Minimised, only what is
// happening stays
export function InferencePanel(): React.JSX.Element {
  const s = useInference();
  const rows = useMemo(() => stats(s.records), [s.records]);
  const labels = new Map(s.layers.map((l) => [l.key, `${configLabel(l.config)} · ${l.imagery.label}`]));
  const [minimised, setMinimised] = useState(false);

  return (
    <div
      className={`pointer-events-auto max-h-[70vh] ${minimised ? "max-w-[38rem]" : "w-[38rem]"} space-y-2 overflow-auto rounded-xl border border-line bg-surface-solid/95 p-3 text-xs shadow-xl`}
    >
      <div className="flex flex-wrap items-center gap-x-3 text-muted" data-testid="inference-status">
        {!s.zoomOk ? (
          <span className="text-amber-300">Zoom in to {s.minZoom}+ to run the model on the tiles in view</span>
        ) : (
          <>
            <span>
              in flight <b className="text-ink">{s.inFlight}</b>/{s.limit}
            </span>
            <span>
              queued <b className="text-ink">{s.queued}</b>
            </span>
            <span>
              dropped <b className="text-ink">{s.dropped}</b>
            </span>
          </>
        )}
        {s.phase && <span className="text-sky-300">{s.phase}</span>}
        {!crossOriginIsolated && <span className="text-amber-300">not cross-origin isolated: WASM runs 1 thread</span>}
        <button
          type="button"
          aria-expanded={!minimised}
          aria-label={minimised ? "Expand the inference panel" : "Minimise the inference panel"}
          title={minimised ? "Expand" : "Minimise"}
          onClick={() => {
            setMinimised(!minimised);
          }}
          className="ml-auto grid size-6 place-items-center rounded hover:bg-white/10"
        >
          {minimised ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
        </button>
      </div>
      {s.error && (
        <div className="truncate text-red-400" title={s.error}>
          {s.error}
        </div>
      )}

      {!minimised && s.layers.length > 0 && (
        <ul className="space-y-0.5" aria-label="Inference layers">
          {s.layers.map((l) => (
            <li key={l.key} className="flex items-center gap-2">
              <button
                type="button"
                aria-pressed={l.visible}
                aria-label={`${l.visible ? "Hide" : "Show"} ${configLabel(l.config)}`}
                onClick={() => {
                  s.toggleLayer(l.key);
                }}
                className="grid size-6 place-items-center rounded hover:bg-white/10"
              >
                {l.visible ? <Eye size={13} /> : <EyeOff size={13} className="text-muted" />}
              </button>
              <span
                className="size-3 shrink-0 rounded-sm border-2"
                style={{ borderColor: l.color, background: `${l.color}40` }}
              />
              <span className={`min-w-0 flex-1 truncate ${l.visible ? "" : "text-muted"}`} title={l.imagery.label}>
                {configLabel(l.config)}
                <span className="text-muted"> · {l.imagery.label}</span>
              </span>
              <span className="shrink-0 text-muted">
                {l.tiles} tiles · {l.buildings} bldg
              </span>
              <button
                type="button"
                title="Download this layer as GeoJSON (lon/lat)"
                aria-label={`Download ${configLabel(l.config)} as GeoJSON`}
                onClick={() => {
                  download(`inference-${l.key.replace(/[^a-z0-9]+/gi, "_")}.geojson`, engine.collection(l.key));
                }}
                className="grid size-6 place-items-center rounded hover:bg-white/10"
              >
                <Download size={13} />
              </button>
            </li>
          ))}
        </ul>
      )}

      {!minimised && rows.length > 0 && (
        <table className="w-full tabular-nums" aria-label="Timings">
          <thead className="text-muted">
            <tr>
              <th
                className="text-left font-normal"
                title="a tile = one model window (at stride 256, a z19 tile); tiles without imagery are left out"
              >
                tiles/s (median ms per tile)
              </th>
              <th className="text-right font-normal">n</th>
              {STEPS.map(([k, name, title]) => (
                <th key={k} className="text-right font-normal" title={title}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.layer}>
                <td className="max-w-56 truncate" title={labels.get(r.layer) ?? r.layer}>
                  {labels.get(r.layer) ?? r.layer}
                </td>
                <td className="text-right">{r.tiles}</td>
                {STEPS.map(([k]) => (
                  <td key={k} className="text-right">
                    <b className="font-medium text-ink">{rate(r.perSecond[k])}</b>{" "}
                    <span className="text-muted">({ms(r.medianMs[k])})</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {!minimised && s.oneTime.length > 0 && (
        <div className="text-muted">
          once:{" "}
          {s.oneTime.map((c, i) => (
            <span key={i} className="mr-2 inline-block" title={JSON.stringify(c.detail)}>
              {c.what} <b className="text-ink">{ms(c.ms)} ms</b>
              {typeof c.detail.modelMb === "number" &&
                ` (ORT wasm ${ms(c.detail.wasmMs as number)}, ${c.detail.modelMb.toFixed(0)} MB, download ${ms(c.detail.downloadMs as number)}, session ${ms(c.detail.sessionMs as number)})`}
              {typeof c.detail.bootMs === "number" &&
                ` (boot ${ms(c.detail.bootMs)}, packages ${ms(c.detail.packagesMs as number)}, import ${ms(c.detail.importMs as number)})`}
            </span>
          ))}
        </div>
      )}

      {!minimised && s.records.length > 0 && (
        <button
          type="button"
          onClick={() => {
            download("inference-timings.json", {
              userAgent: navigator.userAgent,
              cores: navigator.hardwareConcurrency,
              crossOriginIsolated,
              summary: rows.map((r) => ({ ...r, label: labels.get(r.layer) ?? r.layer })),
              oneTime: s.oneTime,
              tiles: s.records,
            });
          }}
          className="flex h-7 items-center gap-1.5 rounded-md bg-white/10 px-2.5 hover:bg-white/15"
        >
          <FileJson size={13} /> Export timings (JSON)
        </button>
      )}
    </div>
  );
}
