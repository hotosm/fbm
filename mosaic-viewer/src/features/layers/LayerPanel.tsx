import { Image as ImageIcon, Link2, Map as MapIcon, Satellite, Shapes, Square, SquareDashed } from "lucide-react";
import { useState } from "react";

import { LAYER_GROUPS, layerGroup, layerKey, type PaneLayer } from "@/state/layers";
import { useSession } from "@/state/session";
import { Panel } from "@/ui/primitives";

const NAMES: Record<string, string> = {
  osm: "OpenStreetMap",
  oam: "OAM imagery",
  imagery: "Dataset imagery",
  gt: "Ground truth",
};
const cap = (s: string): string => `${s[0]?.toUpperCase() ?? ""}${s.slice(1)}`;
const label = (l: PaneLayer): string =>
  l.spec.kind === "pred" ? cap(l.spec.channel) : (NAMES[l.spec.kind] ?? l.spec.kind);

function LayerIcon({ layer }: { layer: PaneLayer }): React.JSX.Element {
  const size = 17;
  switch (layer.spec.kind) {
    case "osm":
      return <MapIcon size={size} />;
    case "oam":
      return <Satellite size={size} />;
    case "imagery":
      return <ImageIcon size={size} />;
    case "gt":
      return <Shapes size={size} />;
    case "pred":
      return layer.spec.channel === "boundary" ? (
        <SquareDashed size={size} />
      ) : layer.spec.channel === "contact" ? (
        <Link2 size={size} />
      ) : (
        <Square size={size} />
      );
  }
}

type Change = (key: string, patch: Partial<Pick<PaneLayer, "visible" | "opacity">>) => void;

// the rail is anchored to the right edge, so widening it only reveals more to the left: every icon keeps its place, and its name and
// opacity slider show up beside it. Rows keep their height, so nothing moves vertically
function RailRow({ layer: l, onChange }: { layer: PaneLayer; onChange: Change }): React.JSX.Element {
  const key = layerKey(l.spec);
  return (
    <li className="flex h-9 items-center justify-end gap-2 pl-3">
      <div className="w-36 shrink-0">
        <div className={`flex items-baseline justify-between text-xs leading-4 ${l.visible ? "" : "text-muted"}`}>
          <span className="truncate">{label(l)}</span>
          <span className="ml-1 text-[10px] text-muted tabular-nums">{Math.round(l.opacity * 100)}</span>
        </div>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={l.opacity}
          aria-label={`${label(l)} opacity`}
          onChange={(e) => {
            onChange(key, { opacity: Number(e.target.value) });
          }}
          className="mt-1 block h-1 w-full"
        />
      </div>
      <button
        type="button"
        aria-pressed={l.visible}
        aria-label={`${l.visible ? "Hide" : "Show"} ${label(l)}`}
        onClick={() => {
          onChange(key, { visible: !l.visible });
        }}
        className={`grid size-9 shrink-0 place-items-center rounded-lg transition ${l.visible ? "bg-accent/25 text-ink" : "text-muted hover:bg-white/10 hover:text-ink"}`}
      >
        <LayerIcon layer={l} />
      </button>
    </li>
  );
}

// widths of the collapsed rail (one 36 px button plus the panel's 1 px left border) and of the open one (12 + 144 + 8 + 36 + 1)
const COLLAPSED = "w-[37px]";
const OPEN = "w-[201px]";

export function LayerPanel(): React.JSX.Element {
  const layers = useSession((s) => s.layers);
  const updateLayer = useSession((s) => s.updateLayer);
  const [hovered, setHovered] = useState(false);
  const [keyboard, setKeyboard] = useState(false);
  // toggling a layer is the end of the interaction, so the rail gets out of the way until the pointer leaves and comes back
  const [dismissed, setDismissed] = useState(false);
  const open = (hovered && !dismissed) || keyboard;

  const change: Change = (key, patch) => {
    updateLayer(key, patch);
    if (patch.visible !== undefined) setDismissed(true);
  };

  return (
    <Panel
      className={`${open ? OPEN : COLLAPSED} overflow-hidden rounded-r-none border-r-0 py-2 transition-[width] duration-200`}
      onPointerEnter={() => {
        setHovered(true);
      }}
      onPointerLeave={() => {
        setHovered(false);
        setDismissed(false);
      }}
      // only keyboard focus keeps it open; a mouse click leaves a focused button behind that must not
      onFocus={(e) => {
        if (e.target.matches(":focus-visible")) setKeyboard(true);
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setKeyboard(false);
      }}
    >
      {LAYER_GROUPS.map(({ id, title }) => {
        const group = layers.filter((l) => layerGroup(l.spec) === id);
        if (group.length === 0) return null;
        return (
          <section
            key={id}
            aria-label={title}
            className="border-t border-line first:border-t-0 [&:not(:first-child)]:mt-2 [&:not(:first-child)]:pt-2"
          >
            <ul className="space-y-2">
              {[...group].reverse().map((l) => (
                <RailRow key={layerKey(l.spec)} layer={l} onChange={change} />
              ))}
            </ul>
          </section>
        );
      })}
    </Panel>
  );
}
