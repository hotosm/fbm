import { Eye, EyeOff, Layers } from "lucide-react";
import { useState } from "react";

import { LAYER_GROUPS, layerGroup, layerKey, type PaneLayer } from "@/state/layers";
import { useSession } from "@/state/session";
import { IconButton, Panel } from "@/ui/primitives";

const NAMES: Record<string, string> = {
  osm: "OpenStreetMap",
  oam: "Source imagery (OAM)",
  imagery: "Dataset imagery",
  gt: "Ground truth",
};

function label(l: PaneLayer): string {
  return l.spec.kind === "pred"
    ? `${l.spec.channel[0]?.toUpperCase() ?? ""}${l.spec.channel.slice(1)} (${l.spec.set})`
    : (NAMES[l.spec.kind] ?? l.spec.kind);
}

function LayerRow({
  layer: l,
  onChange,
}: {
  layer: PaneLayer;
  onChange: (key: string, patch: Partial<Pick<PaneLayer, "visible" | "opacity">>) => void;
}): React.JSX.Element {
  const key = layerKey(l.spec);
  return (
    <li className="rounded-lg px-1 py-1 hover:bg-white/5">
      <div className="flex items-center gap-1">
        <IconButton
          icon={l.visible ? Eye : EyeOff}
          label={`${l.visible ? "Hide" : "Show"} ${label(l)}`}
          onClick={() => {
            onChange(key, { visible: !l.visible });
          }}
        />
        <span className={`min-w-0 flex-1 truncate ${l.visible ? "" : "text-muted"}`}>{label(l)}</span>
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
        className="ml-9 mt-1 h-1 w-[calc(100%-2.25rem)]"
      />
    </li>
  );
}

export function LayerPanel(): React.JSX.Element {
  const layers = useSession((s) => s.layers);
  const updateLayer = useSession((s) => s.updateLayer);
  const [open, setOpen] = useState(true);
  return (
    <Panel className="max-h-[calc(100vh-6rem)] w-64 overflow-y-auto text-sm">
      <button
        type="button"
        onClick={() => {
          setOpen(!open);
        }}
        className="flex w-full items-center gap-2 px-3 py-2 text-left font-medium"
      >
        <Layers size={15} className="text-muted" />
        Layers
      </button>
      {open &&
        LAYER_GROUPS.map(({ id, title }) => {
          const group = layers.filter((l) => layerGroup(l.spec) === id);
          if (group.length === 0) return null;
          return (
            <section key={id} className="border-t border-line px-2 py-2">
              <h3 className="px-1 pb-1 text-[10px] font-medium uppercase tracking-wider text-muted">{title}</h3>
              <ul className="space-y-1">
                {[...group].reverse().map((l) => (
                  <LayerRow key={layerKey(l.spec)} layer={l} onChange={updateLayer} />
                ))}
              </ul>
            </section>
          );
        })}
    </Panel>
  );
}
