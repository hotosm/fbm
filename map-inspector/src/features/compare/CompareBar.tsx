import { ArrowLeftRight, Box, ChevronsLeftRight, Columns2, Database, Diff, Shapes, Zap } from "lucide-react";
import { useMemo } from "react";

import { channelName, OVERLAYS } from "@/core/manifest";
import { type PredictionInfo } from "@/sources/types";
import { type CompareMode, type CompareSubject, useCompare } from "@/state/compare";
import { useDatasetSpecs } from "@/state/datasets";
import { Dropdown } from "@/ui/Dropdown";
import { IconButton, Segmented, Slider } from "@/ui/primitives";

import { type Sides } from "./layers";

const MODES = [
  { id: "side", label: "Side by side", icon: Columns2 },
  { id: "swipe", label: "Swipe", icon: ChevronsLeftRight },
  { id: "blink", label: "Blink", icon: Zap },
  { id: "diff", label: "Difference", icon: Diff },
] as const;

interface Props {
  readonly sides: Sides | null;
  readonly models: readonly PredictionInfo[];
  readonly channels: readonly string[]; // channels both models have
}

// what a channel button says: the channel's name, which the two sets may spell differently ("Depth/Vector x" when one keeps a depth map in
// the third slot and the other a vector component)
function overlayLabel(id: (typeof OVERLAYS)[number], sides: Sides | null, models: readonly PredictionInfo[]): string {
  if (id === "polygons") return "Polygons";
  const named = (side: string | undefined): string => channelName(models.find((m) => m.id === side)?.channelNames, id);
  const a = named(sides?.a),
    b = named(sides?.b);
  return a === b ? a : `${a}/${b}`;
}

// everything that decides what is compared and how, in one strip above the maps
export function CompareBar({ sides, models, channels }: Props): React.JSX.Element {
  const { subject, mode, channel, base, opacity, groundTruth, set, setSide, swap } = useCompare();

  const specs = useDatasetSpecs((s) => s.specs);
  const options = useMemo(
    () =>
      subject === "models"
        ? models.map((m) => ({ id: m.id, label: m.label, hint: m.channels.join(", ") }))
        : specs.map((d) => ({ id: d.id, label: d.label })),
    [subject, models, specs],
  );
  const Icon = subject === "models" ? Box : Database;

  return (
    <div className="z-20 flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-surface-solid px-3 py-1.5">
      <Segmented<CompareSubject>
        label="Compare"
        value={subject}
        onChange={(id) => {
          set({ subject: id });
        }}
        options={[
          { id: "models", label: "Predictions", icon: Box },
          { id: "datasets", label: "Labels", icon: Database },
        ]}
      />

      <div className="flex items-center">
        <Dropdown
          icon={Icon}
          title="Side A"
          options={options}
          value={sides?.a ?? null}
          onChange={(id) => {
            setSide("a", id);
          }}
          noneLabel={subject === "models" ? "Open a folder to load predictions" : "No labels"}
          disabled={options.length === 0}
          width="w-64"
        />
        <IconButton icon={ArrowLeftRight} label="Swap sides" onClick={swap} />
        <Dropdown
          icon={Icon}
          title="Side B"
          options={options}
          value={sides?.b ?? null}
          onChange={(id) => {
            setSide("b", id);
          }}
          noneLabel={subject === "models" ? "Open a folder to load predictions" : "No labels"}
          disabled={options.length === 0}
          width="w-64"
        />
      </div>

      <Segmented<CompareMode>
        label="View"
        value={mode}
        onChange={(id) => {
          set({ mode: id });
        }}
        options={MODES}
      />

      {subject === "models" && (
        <Segmented
          label="Channel"
          value={channel}
          onChange={(id) => {
            set({ channel: id });
          }}
          options={OVERLAYS.map((id) => ({
            id,
            label: overlayLabel(id, sides, models),
            disabled: !channels.includes(id),
          }))}
        />
      )}

      <Segmented
        label="Base map"
        value={base}
        onChange={(id) => {
          set({ base: id });
        }}
        options={[
          { id: "oam", label: "OAM" },
          { id: "imagery", label: "Dataset" },
          { id: "osm", label: "OSM" },
        ]}
      />

      <div className="flex w-32 items-center gap-2 text-xs text-muted">
        <span>Overlay</span>
        <Slider
          label="Overlay opacity"
          value={opacity}
          onChange={(v) => {
            set({ opacity: v });
          }}
        />
      </div>

      {subject === "models" && (
        <IconButton
          icon={Shapes}
          label="Show ground truth under the predictions"
          active={groundTruth}
          onClick={() => {
            set({ groundTruth: !groundTruth });
          }}
        />
      )}

      {subject === "datasets" && specs.length < 2 && (
        <span className="text-xs text-muted">Only one set of labels is available so far</span>
      )}
    </div>
  );
}
