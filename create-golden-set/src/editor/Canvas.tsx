/* eslint-disable react-hooks/refs --
   the shapes on the canvas are worked with the pointer, the keyboard has its own shortcuts (see the sidebar); the refs are
   only read in the pointer handlers, which the render helpers create but do not call */
import { type PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";

import {
  bbox,
  boxCenter,
  centroid,
  insertPoint,
  overlaps,
  type Pt,
  rectFrom3,
  removePoint,
  type Rings,
  rotate,
  scale,
  svgPath,
  translate,
  withPoint,
} from "@/core/geometry";
import { type Label, strength } from "@/core/types";
import { imageUrl, probabilityUrl } from "@/state/api";
import { HOME, useEditor } from "@/state/editor";

const COLORS = {
  weak: "#ef4444",
  unsure: "#f59e0b",
  strong: "#22c55e",
  accepted: "#22c55e",
  edited: "#38bdf8",
  drawn: "#38bdf8",
} as const;

function color(l: Label): string {
  return l.status === "original" ? COLORS[strength(l.signal)] : COLORS[l.status];
}

type Gesture =
  | { kind: "pan"; client: Pt; view: { x: number; y: number; w: number }; moved: boolean }
  | { kind: "move"; id: string; start: Pt; rings: Rings; moved: boolean }
  | { kind: "scale"; id: string; anchor: Pt; corner: Pt; rings: Rings; moved: boolean }
  | { kind: "rotate"; id: string; center: Pt; start: number; rings: Rings; moved: boolean }
  | { kind: "vertex"; id: string; ring: number; index: number; rings: Rings; moved: boolean };

const SNAP = Math.PI / 12; // shift snaps a rotation to 15°
const NEIGHBOUR_ZOOM = 20; // the dimmed neighbours need less detail, and 64 tiles each at z22 would be slow

// the titiler tiles at `zoom` covering z19 tile (x, y), placed in the pixels of a tile `size` wide that is `dx`, `dy` tiles away
function droneTiles(url: string, zoom: number, x: number, y: number, dx: number, dy: number, size: number) {
  const f = 2 ** (zoom - 19);
  const step = size / f;
  const out = [];
  for (let j = 0; j < f; j++)
    for (let i = 0; i < f; i++)
      out.push({
        key: `${zoom}/${(x + dx) * f + i}/${(y + dy) * f + j}`,
        href: url
          .replace("{z}", String(zoom))
          .replace("{x}", String((x + dx) * f + i))
          .replace("{y}", String((y + dy) * f + j)),
        x: dx * size + i * step,
        y: dy * size + j * step,
        size: step,
      });
  return out;
}

export function Canvas(): React.JSX.Element {
  const s = useEditor();
  const { tile, labels, view, selected, editing, tool, draft } = s;
  const box = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const [px, setPx] = useState(800);
  const [cursor, setCursor] = useState<Pt | null>(null);
  const [panKey, setPanKey] = useState(false);
  const [hover, setHover] = useState<string | null>(null);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setPx(Math.max(200, Math.min(el.clientWidth, el.clientHeight)));
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
    };
  }, []);

  // space held: drag anywhere to pan
  useEffect(() => {
    const down = (e: KeyboardEvent): void => {
      if (e.code === "Space" && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement)) {
        e.preventDefault();
        setPanKey(true);
      }
    };
    const up = (e: KeyboardEvent): void => {
      if (e.code === "Space") setPanKey(false);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  const toTile = (clientX: number, clientY: number): Pt => {
    const m = svg.current?.getScreenCTM();
    if (!m) return [0, 0];
    const p = new DOMPoint(clientX, clientY).matrixTransform(m.inverse());
    return [p.x, p.y];
  };

  // the wheel zooms around the pointer; it must be able to prevent the page from scrolling, so it is not a React handler
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const wheel = (e: WheelEvent): void => {
      e.preventDefault();
      const v = useEditor.getState().view;
      const [x, y] = toTile(e.clientX, e.clientY);
      const w = Math.min(1200, Math.max(12, v.w * Math.exp(e.deltaY * 0.0015)));
      useEditor.getState().setView({ x: x - (x - v.x) * (w / v.w), y: y - (y - v.y) * (w / v.w), w });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", wheel);
    };
  }, []);

  const u = view.w / px; // tile px per screen px: handles keep their size on screen at any zoom

  const unlabelled = useMemo(
    () => s.predicted.filter((p) => p.onTile && !labels.some((l) => overlaps(l.rings, p.rings))),
    [s.predicted, labels],
  );

  if (!tile) return <div ref={box} className="flex-1" />;
  const [project, tx, ty] = tile.key.split("/").map(Number) as [number, number, number];
  const sel = labels.find((l) => l.id === selected) ?? null;
  const edited = labels.find((l) => l.id === editing) ?? null;

  const begin = (e: ReactPointerEvent, g: Gesture): void => {
    e.stopPropagation();
    svg.current?.setPointerCapture(e.pointerId);
    gesture.current = g;
  };

  const startPan = (e: ReactPointerEvent): void => {
    begin(e, { kind: "pan", client: [e.clientX, e.clientY], view, moved: false });
  };

  const onBackgroundDown = (e: ReactPointerEvent): void => {
    if (e.button === 1 || e.button === 2 || panKey) {
      startPan(e);
      return;
    }
    if (e.button !== 0) return;
    const p = toTile(e.clientX, e.clientY);
    if (tool === "polygon") {
      const first = draft[0];
      if (first && draft.length >= 3 && Math.hypot(p[0] - first[0], p[1] - first[1]) < 8 * u) {
        s.add([draft]);
        s.setDraft([]);
      } else s.setDraft([...draft, p]);
      return;
    }
    if (tool === "rect") {
      const [a, b] = draft;
      if (a && b) {
        s.add([rectFrom3(a, b, p)]);
        s.setDraft([]);
      } else s.setDraft([...draft, p]);
      return;
    }
    startPan(e); // a click on nothing deselects, a drag pans
  };

  const onLabelDown = (e: ReactPointerEvent, l: Label): void => {
    if (tool !== "select" || panKey || e.button !== 0) return; // drawing: the background handler adds the point
    if (selected !== l.id) s.select(l.id);
    begin(e, { kind: "move", id: l.id, start: toTile(e.clientX, e.clientY), rings: l.rings, moved: false });
  };

  const onMove = (e: ReactPointerEvent): void => {
    const p = toTile(e.clientX, e.clientY);
    setCursor(p);
    const g = gesture.current;
    if (!g) return;
    if (g.kind === "pan") {
      const k = g.view.w / px;
      const [dx, dy] = [(e.clientX - g.client[0]) * k, (e.clientY - g.client[1]) * k];
      if (Math.abs(dx) + Math.abs(dy) > 2 * k) g.moved = true;
      s.setView({ x: g.view.x - dx, y: g.view.y - dy, w: g.view.w });
      return;
    }
    const first = !g.moved;
    g.moved = true;
    let rings: Rings;
    if (g.kind === "move") rings = translate(g.rings, p[0] - g.start[0], p[1] - g.start[1]);
    else if (g.kind === "vertex") rings = withPoint(g.rings, g.ring, g.index, p);
    else if (g.kind === "rotate") {
      let a = Math.atan2(p[1] - g.center[1], p[0] - g.center[0]) - g.start;
      if (e.shiftKey) a = Math.round(a / SNAP) * SNAP;
      rings = rotate(g.rings, g.center, a);
    } else {
      const span = (q: number, a: number, c: number): number => (Math.abs(c - a) < 1e-6 ? 1 : (q - a) / (c - a));
      let sx = span(p[0], g.anchor[0], g.corner[0]);
      let sy = span(p[1], g.anchor[1], g.corner[1]);
      if (e.shiftKey) sx = sy = Math.max(sx, sy);
      rings = scale(g.rings, g.anchor, sx, sy);
    }
    s.update(g.id, rings, first); // the gesture is one step to undo
  };

  const onUp = (e: ReactPointerEvent): void => {
    const g = gesture.current;
    gesture.current = null;
    if (svg.current?.hasPointerCapture(e.pointerId)) svg.current.releasePointerCapture(e.pointerId);
    if (g?.kind === "pan" && !g.moved && e.button === 0) {
      s.select(null);
      s.edit(null);
    }
  };

  const vertexHandles = (l: Label): React.JSX.Element[] =>
    l.rings.flatMap((ring, ri) => [
      ...ring.map((q, i) => {
        const next = ring[(i + 1) % ring.length] ?? q;
        const mid: Pt = [(q[0] + next[0]) / 2, (q[1] + next[1]) / 2];
        return (
          <circle
            key={`m${ri}-${i}`}
            cx={mid[0]}
            cy={mid[1]}
            r={3.5 * u}
            className="cursor-copy fill-white/30 stroke-white"
            strokeWidth={u}
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              const rings = insertPoint(l.rings, ri, i + 1, mid);
              s.update(l.id, rings);
              begin(e, { kind: "vertex", id: l.id, ring: ri, index: i + 1, rings, moved: true });
            }}
          >
            <title>drag to add a point</title>
          </circle>
        );
      }),
      ...ring.map((q, i) => (
        <circle
          key={`v${ri}-${i}`}
          cx={q[0]}
          cy={q[1]}
          r={5 * u}
          className="cursor-move fill-white stroke-sky-500"
          strokeWidth={1.5 * u}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            if (e.altKey) {
              e.stopPropagation();
              s.update(l.id, removePoint(l.rings, ri, i));
              return;
            }
            begin(e, { kind: "vertex", id: l.id, ring: ri, index: i, rings: l.rings, moved: false });
          }}
          onDoubleClick={(e) => {
            e.stopPropagation();
            s.update(l.id, removePoint(l.rings, ri, i));
          }}
        >
          <title>drag to move · alt-click or double-click to remove</title>
        </circle>
      )),
    ]);

  const transformBox = (l: Label): React.JSX.Element => {
    const b = bbox(l.rings);
    const pad = 3 * u;
    const corners: Pt[] = [
      [b.x0 - pad, b.y0 - pad],
      [b.x1 + pad, b.y0 - pad],
      [b.x1 + pad, b.y1 + pad],
      [b.x0 - pad, b.y1 + pad],
    ];
    const top: Pt = [(b.x0 + b.x1) / 2, b.y0 - pad - 22 * u];
    return (
      <g>
        <rect
          x={b.x0 - pad}
          y={b.y0 - pad}
          width={b.x1 - b.x0 + 2 * pad}
          height={b.y1 - b.y0 + 2 * pad}
          fill="none"
          className="stroke-white/80"
          strokeWidth={u}
          strokeDasharray={`${4 * u} ${3 * u}`}
          pointerEvents="none"
        />
        <line x1={top[0]} y1={top[1]} x2={top[0]} y2={b.y0 - pad} className="stroke-white/80" strokeWidth={u} />
        <circle
          cx={top[0]}
          cy={top[1]}
          r={5.5 * u}
          className="cursor-grab fill-white stroke-slate-900"
          strokeWidth={u}
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            const c = boxCenter(b);
            const p = toTile(e.clientX, e.clientY);
            begin(e, {
              kind: "rotate",
              id: l.id,
              center: c,
              start: Math.atan2(p[1] - c[1], p[0] - c[0]),
              rings: l.rings,
              moved: false,
            });
          }}
        >
          <title>drag to rotate · shift snaps to 15°</title>
        </circle>
        {corners.map((c, i) => {
          const anchor = corners[(i + 2) % 4] ?? c;
          return (
            <rect
              key={i}
              x={c[0] - 4.5 * u}
              y={c[1] - 4.5 * u}
              width={9 * u}
              height={9 * u}
              className={`fill-white stroke-slate-900 ${i % 2 === 0 ? "cursor-nwse-resize" : "cursor-nesw-resize"}`}
              strokeWidth={u}
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                begin(e, { kind: "scale", id: l.id, anchor, corner: c, rings: l.rings, moved: false });
              }}
            >
              <title>drag to resize · shift keeps the proportions</title>
            </rect>
          );
        })}
      </g>
    );
  };

  // the round buttons at a label's corner: × removes it, ✓ keeps it as it is, ✎ edits its points
  const badges = (l: Label): React.JSX.Element | null => {
    const b = bbox(l.rings);
    const r = 7 * u;
    const at = (i: number): Pt => [b.x1 + r * 0.6 + i * 2.3 * r, b.y0 - r * 0.6];
    if (l.status === "accepted") {
      const [x, y] = at(0);
      return (
        <g pointerEvents="none">
          <circle cx={x} cy={y} r={r * 0.7} fill={COLORS.strong} />
          <path d={check(x, y, r * 0.7)} fill="none" stroke="white" strokeWidth={1.6 * u} />
        </g>
      );
    }
    if (l.status !== "original") return null;
    const kind = strength(l.signal);
    const buttons: { icon: string; color: string; title: string; act: () => void }[] = [];
    if (kind !== "weak")
      buttons.push({
        icon: "check",
        color: COLORS.strong,
        title: "keep as it is",
        act: () => {
          s.setStatus(l.id, "accepted");
        },
      });
    // a strong label shows ✎ only under the pointer, so a dense tile is not covered in buttons
    if (kind === "unsure" || (kind === "strong" && (hover === l.id || selected === l.id)))
      buttons.push({
        icon: "edit",
        color: "#64748b",
        title: "modify",
        act: () => {
          s.edit(l.id);
        },
      });
    if (kind !== "strong")
      buttons.push({
        icon: "x",
        color: COLORS.weak,
        title: "remove",
        act: () => {
          s.remove(l.id);
        },
      });
    return (
      <g>
        {buttons.map((btn, i) => {
          const [x, y] = at(i);
          return (
            <g
              key={btn.icon}
              className="cursor-pointer"
              onPointerDown={(e) => {
                e.stopPropagation();
              }}
              onClick={(e) => {
                e.stopPropagation();
                btn.act();
              }}
            >
              <title>{btn.title}</title>
              <circle cx={x} cy={y} r={r} fill={btn.color} stroke="white" strokeWidth={u} />
              <path
                d={btn.icon === "check" ? check(x, y, r) : btn.icon === "x" ? cross(x, y, r) : pencil(x, y, r)}
                fill="none"
                stroke="white"
                strokeWidth={1.6 * u}
                strokeLinecap="round"
              />
            </g>
          );
        })}
      </g>
    );
  };

  const signalText = (l: Label): string =>
    l.signal === null ? "no signal measured" : `model signal ${(l.signal * 100).toFixed(0)}%`;

  const drone = s.showDrone && tile.drone && tile.drone.zoom > 19 ? tile.drone : null;
  const drawing = tool !== "select";
  const preview: Pt[] = cursor ? [...draft, cursor] : [...draft];

  return (
    <div ref={box} className="relative flex flex-1 items-center justify-center overflow-hidden">
      <svg
        ref={svg}
        width={px}
        height={px}
        viewBox={`${view.x} ${view.y} ${view.w} ${view.w}`}
        className={`touch-none select-none ${panKey ? "cursor-grab" : drawing ? "cursor-crosshair" : "cursor-default"}`}
        onPointerDown={onBackgroundDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerLeave={() => {
          setCursor(null);
        }}
        onContextMenu={(e) => {
          e.preventDefault();
        }}
      >
        <defs>
          <filter id="probability">
            {/* white with the probability as alpha, tinted magenta */}
            <feColorMatrix type="matrix" values="1 0 0 0 0  0 0 0 0 0  1 0 0 0 0.2  0 0 0 0.7 0" />
          </filter>
        </defs>
        <rect x={HOME.x - 2000} y={HOME.y - 2000} width={4000} height={4000} fill="#0b0d10" />
        {tile.neighbours.map(([dx, dy]) => (
          <image
            key={`${dx},${dy}`}
            href={imageUrl(`${project}/${tx + dx}/${ty + dy}`)}
            x={dx * tile.size}
            y={dy * tile.size}
            width={tile.size}
            height={tile.size}
            preserveAspectRatio="none"
            style={{ imageRendering: view.w < 120 ? "pixelated" : "auto" }}
          />
        ))}
        <image
          href={imageUrl(tile.key)}
          x={0}
          y={0}
          width={tile.size}
          height={tile.size}
          preserveAspectRatio="none"
          style={{ imageRendering: view.w < 120 ? "pixelated" : "auto" }}
        />
        {/* drawn over the dataset's image, which shows while they load */}
        {drone &&
          [[0, 0] as const, ...tile.neighbours].flatMap(([dx, dy]) =>
            droneTiles(
              drone.url,
              dx === 0 && dy === 0 ? drone.zoom : Math.min(drone.zoom, NEIGHBOUR_ZOOM),
              tx,
              ty,
              dx,
              dy,
              tile.size,
            ).map((t) => (
              <image
                key={t.key}
                href={t.href}
                x={t.x}
                y={t.y}
                width={t.size}
                height={t.size}
                preserveAspectRatio="none"
                pointerEvents="none"
              />
            )),
          )}
        {s.showProbability && (
          <image
            href={probabilityUrl(tile.key)}
            x={0}
            y={0}
            width={tile.size}
            height={tile.size}
            preserveAspectRatio="none"
            filter="url(#probability)"
            pointerEvents="none"
          />
        )}
        {/* the neighbouring tiles are context: dimmed, outside the tile's border */}
        <path
          d={`M-2000,-2000H2256V2256H-2000Z M0,0V${tile.size}H${tile.size}V0Z`}
          fill="#0b0d10"
          fillOpacity={0.6}
          fillRule="evenodd"
          pointerEvents="none"
        />
        <rect
          x={0}
          y={0}
          width={tile.size}
          height={tile.size}
          fill="none"
          stroke="white"
          strokeOpacity={0.8}
          strokeWidth={1.5 * u}
          pointerEvents="none"
        />

        {s.showPredicted && !s.hideLabels && (
          <g pointerEvents="none">
            {s.predicted.map((p, i) => (
              <path
                key={i}
                d={svgPath(p.rings)}
                fill="none"
                stroke="#22d3ee"
                strokeOpacity={p.onTile ? 0.9 : 0.4}
                strokeWidth={1.2 * u}
                strokeDasharray={`${3 * u} ${2 * u}`}
              />
            ))}
          </g>
        )}

        {!s.hideLabels &&
          labels.map((l) => {
            const c = color(l);
            const isSel = l.id === selected;
            return (
              <path
                key={l.id}
                d={svgPath(l.rings)}
                fill={c}
                fillOpacity={l.status === "accepted" ? 0.15 : 0.35}
                fillRule="evenodd"
                stroke={isSel ? "white" : c}
                strokeWidth={(isSel ? 2 : 1.4) * u}
                className={tool === "select" && !panKey ? "cursor-move" : ""}
                onPointerDown={(e) => {
                  onLabelDown(e, l);
                }}
                onPointerEnter={() => {
                  setHover(l.id);
                }}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  if (tool === "select") s.edit(l.id);
                }}
              >
                <title>{`${l.osmId ? `osm ${l.osmId} · ` : ""}${signalText(l)} · ${l.status}`}</title>
              </path>
            );
          })}

        {!s.hideLabels &&
          s.showPredicted &&
          tool === "select" &&
          s.showBadges &&
          unlabelled.map((p, i) => {
            const [x, y] = centroid(p.rings);
            const r = 7 * u;
            return (
              <g
                key={`add${i}`}
                className="cursor-pointer"
                onPointerDown={(e) => {
                  e.stopPropagation();
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  s.add(p.rings);
                }}
              >
                <title>the model sees a building with no label: add it as a label</title>
                <circle cx={x} cy={y} r={r} fill="#0891b2" stroke="white" strokeWidth={u} />
                <path d={plus(x, y, r)} stroke="white" strokeWidth={1.6 * u} strokeLinecap="round" />
              </g>
            );
          })}

        {!s.hideLabels && s.showBadges && tool === "select" && labels.map((l) => <g key={`b${l.id}`}>{badges(l)}</g>)}

        {!s.hideLabels && sel && !edited && tool === "select" && transformBox(sel)}
        {!s.hideLabels && edited && (
          <g>
            <path d={svgPath(edited.rings)} fill="none" stroke="white" strokeWidth={1.5 * u} pointerEvents="none" />
            {vertexHandles(edited)}
          </g>
        )}

        {drawing && preview.length > 0 && (
          <g pointerEvents="none">
            {tool === "rect" && preview.length === 3 ? (
              <path
                d={svgPath([rectFrom3(preview[0] ?? [0, 0], preview[1] ?? [0, 0], preview[2] ?? [0, 0])])}
                fill="#38bdf8"
                fillOpacity={0.3}
                stroke="#38bdf8"
                strokeWidth={1.5 * u}
              />
            ) : (
              <polyline
                points={preview.map(([x, y]) => `${x},${y}`).join(" ")}
                fill={tool === "polygon" ? "#38bdf8" : "none"}
                fillOpacity={0.2}
                stroke="#38bdf8"
                strokeWidth={1.5 * u}
              />
            )}
            {draft.map(([x, y], i) => (
              <circle key={i} cx={x} cy={y} r={(i === 0 ? 5 : 3.5) * u} fill="white" stroke="#38bdf8" strokeWidth={u} />
            ))}
          </g>
        )}
      </svg>
    </div>
  );
}

function check(x: number, y: number, r: number): string {
  return `M${x - r * 0.45},${y} L${x - r * 0.1},${y + r * 0.35} L${x + r * 0.45},${y - r * 0.35}`;
}

function cross(x: number, y: number, r: number): string {
  const k = r * 0.4;
  return `M${x - k},${y - k} L${x + k},${y + k} M${x + k},${y - k} L${x - k},${y + k}`;
}

function plus(x: number, y: number, r: number): string {
  const k = r * 0.5;
  return `M${x - k},${y} L${x + k},${y} M${x},${y - k} L${x},${y + k}`;
}

function pencil(x: number, y: number, r: number): string {
  const k = r * 0.45;
  return `M${x - k},${y + k} L${x - k + 0.1 * r},${y + k - 0.35 * r} L${x + k - 0.15 * r},${y - k} L${x + k},${y - k + 0.15 * r} L${x - k + 0.35 * r},${y + k - 0.1 * r} Z`;
}
