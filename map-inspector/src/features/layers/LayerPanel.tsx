import {
  Ban,
  Image as ImageIcon,
  Link2,
  Map as MapIcon,
  Pentagon,
  Satellite,
  Shapes,
  Square,
  SquareDashed,
  Waypoints,
} from "lucide-react";
import { useState } from "react";

import { channelName } from "@/core/manifest";
import { type PredictionInfo } from "@/sources/types";
import { LAYER_GROUPS, layerGroup, layerKey, type PaneLayer } from "@/state/layers";
import { useSession } from "@/state/session";
import { Slider } from "@/ui/primitives";

const NAMES: Record<string, string> = {
  osm: "OpenStreetMap",
  oam: "OAM imagery",
  imagery: "Dataset imagery",
  gt: "Ground truth",
  coverage: "Outside dataset",
  polygons: "Polygons",
  corners: "Corners",
};
// a prediction channel is named by its set: the third slot holds a depth map, or a vector's x, in some sets
const labeller =
  (sets: readonly PredictionInfo[]) =>
  (l: PaneLayer): string => {
    if (l.spec.kind !== "pred") return NAMES[l.spec.kind] ?? l.spec.kind;
    const spec = l.spec;
    return channelName(sets.find((s) => s.id === spec.set)?.channelNames, spec.channel);
  };

function LayerIcon({ layer }: { layer: PaneLayer }): React.JSX.Element {
  const size = 17;
  switch (layer.spec.kind) {
    case "osm":
      return <MapIcon size={size} />;
    case "oam":
      return <Satellite size={size} />;
    case "imagery":
      return <ImageIcon size={size} />;
    case "coverage":
      return <Ban size={size} />;
    case "gt":
    case "diff":
      return <Shapes size={size} />;
    case "polygons":
      return <Pentagon size={size} />;
    case "corners":
      return <Waypoints size={size} />;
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
function RailRow({
  layer: l,
  onChange,
  open,
  label,
}: {
  layer: PaneLayer;
  onChange: Change;
  open: boolean;
  label: (l: PaneLayer) => string;
}): React.JSX.Element {
  const key = layerKey(l.spec);
  return (
    <li className="flex h-10 items-center justify-end gap-2">
      {/* laid out at full size at all times and faded, so nothing reflows or is cut off piece by piece while the panel widens */}
      <div
        aria-hidden={!open}
        className={`w-36 shrink-0 transition-opacity duration-150 ${open ? "opacity-100" : "pointer-events-none opacity-0"}`}
      >
        <div className={`mb-[6.8px] truncate text-xs leading-4 ${l.visible ? "" : "text-muted"}`}>{label(l)}</div>
        <Slider
          label={`${label(l)} opacity`}
          value={l.opacity}
          onChange={(opacity) => {
            onChange(key, { opacity });
          }}
        />
      </div>
      <button
        type="button"
        aria-pressed={l.visible}
        aria-label={`${l.visible ? "Hide" : "Show"} ${label(l)}`}
        onClick={() => {
          onChange(key, { visible: !l.visible });
        }}
        className={`grid size-9 shrink-0 place-items-center rounded-lg transition ${l.visible ? "bg-white/15 text-ink" : "bg-white/[0.07] text-muted hover:bg-white/10 hover:text-ink"}`}
      >
        <LayerIcon layer={l} />
      </button>
    </li>
  );
}

// the panel is padded 12 px on every side, the same step as the gaps between buttons and groups. Collapsed it is that padding around one
// 36 px button plus its 1 px left border (12 + 36 + 12 + 1); open it also holds the 144 px name and slider and an 8 px gap. Its rows
// are always laid out at their open size inside a clipping wrapper, so only the panel's width changes while it opens and nothing inside
// is measured or wrapped again on every frame
const COLLAPSED = "w-[61px]";
const OPEN = "w-[213px]";

export function LayerPanel(): React.JSX.Element {
  const layers = useSession((s) => s.layers);
  const updateLayer = useSession((s) => s.updateLayer);
  const label = labeller(useSession((s) => s.predictionList));
  const [hovered, setHovered] = useState(false);
  const [keyboard, setKeyboard] = useState(false);
  const open = hovered || keyboard;

  return (
    // the same chrome as the top bar: solid, flat, a hairline border, left corners rounded; it sits against the map's right edge, halfway down
    <div
      role="group"
      aria-label="Layers"
      className={`${open ? OPEN : COLLAPSED} rounded-l-2xl border-y border-l border-line bg-surface-solid px-3 py-3 transition-[width] duration-150 ease-out`}
      onPointerEnter={() => {
        setHovered(true);
      }}
      onPointerLeave={() => {
        setHovered(false);
      }}
      // only keyboard focus keeps it open; a mouse click leaves a focused button behind, which must not hold it open after the pointer leaves
      onFocus={(e) => {
        if (e.target.matches(":focus-visible")) setKeyboard(true);
      }}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget)) setKeyboard(false);
      }}
    >
      <div className="flex justify-end overflow-hidden">
        <div className="w-[188px] shrink-0">
          {LAYER_GROUPS.map(({ id, title }) => {
            const group = layers.filter((l) => layerGroup(l.spec) === id);
            if (group.length === 0) return null;
            return (
              <section
                key={id}
                aria-label={title}
                className="border-t border-line first:border-t-0 [&:not(:first-child)]:mt-3 [&:not(:first-child)]:pt-3"
              >
                <ul className="space-y-3">
                  {[...group].reverse().map((l) => (
                    <RailRow key={layerKey(l.spec)} layer={l} onChange={updateLayer} open={open} label={label} />
                  ))}
                </ul>
              </section>
            );
          })}
        </div>
      </div>
    </div>
  );
}
