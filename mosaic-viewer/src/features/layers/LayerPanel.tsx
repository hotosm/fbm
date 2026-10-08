import { Image as ImageIcon, Link2, Map as MapIcon, Satellite, Shapes, Square, SquareDashed } from "lucide-react";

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

// an icon toggles the layer; hovering or focusing it slides out its name and opacity to the left
function RailItem({ layer: l, onChange }: { layer: PaneLayer; onChange: Change }): React.JSX.Element {
  const key = layerKey(l.spec);
  return (
    <li className="group relative">
      <button
        type="button"
        aria-pressed={l.visible}
        aria-label={`${l.visible ? "Hide" : "Show"} ${label(l)}`}
        onClick={() => {
          onChange(key, { visible: !l.visible });
        }}
        className={`grid size-9 place-items-center rounded-lg transition ${l.visible ? "bg-accent/25 text-ink" : "text-muted hover:bg-white/10 hover:text-ink"}`}
      >
        <LayerIcon layer={l} />
      </button>
      <div className="invisible absolute right-full top-1/2 z-30 mr-2 w-44 -translate-y-1/2 rounded-xl border border-line bg-surface-solid p-2.5 opacity-0 shadow-2xl transition group-focus-within:visible group-focus-within:opacity-100 group-hover:visible group-hover:opacity-100">
        <div className="mb-1 flex items-center justify-between text-xs">
          <span className={l.visible ? "" : "text-muted"}>{label(l)}</span>
          <span className="text-muted">{Math.round(l.opacity * 100)}%</span>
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
          className="h-1 w-full"
        />
      </div>
    </li>
  );
}

// the whole stack as a one-icon-wide rail, groups separated by rules, top-most group first
export function LayerPanel(): React.JSX.Element {
  const layers = useSession((s) => s.layers);
  const updateLayer = useSession((s) => s.updateLayer);
  return (
    <Panel className="p-1">
      {LAYER_GROUPS.map(({ id, title }) => {
        const group = layers.filter((l) => layerGroup(l.spec) === id);
        if (group.length === 0) return null;
        return (
          <section
            key={id}
            aria-label={title}
            className="border-t border-line first:border-t-0 [&:not(:first-child)]:mt-1 [&:not(:first-child)]:pt-1"
          >
            <ul className="space-y-0.5">
              {[...group].reverse().map((l) => (
                <RailItem key={layerKey(l.spec)} layer={l} onChange={updateLayer} />
              ))}
            </ul>
          </section>
        );
      })}
    </Panel>
  );
}
