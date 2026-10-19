import { BrainCircuit, Eye, Pencil, ScanSearch } from "lucide-react";

import { InferenceControls } from "@/features/inference/InferenceControls";
import { VectorControls } from "@/features/vector/VectorControls";
import { type ExploreMode, useSession } from "@/state/session";
import { useVector } from "@/state/vectorSearch";
import { Segmented } from "@/ui/primitives";

// what the explore view is for, in one strip above the map like the comparison view's; Search adds its own controls to it, and is only
// offered when a search service is configured; Inference (a model run in the browser on the tiles in view) adds its options
export function ExploreBar(): React.JSX.Element {
  const mode = useSession((s) => s.exploreMode);
  const setMode = useSession((s) => s.setExploreMode);
  const hasService = useVector((s) => s.api !== null);
  const searching = mode === "search" && hasService;

  return (
    <div className="z-20 flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-surface-solid px-3 py-1.5">
      <Segmented<ExploreMode>
        label="Mode"
        value={searching ? mode : mode === "search" ? "view" : mode}
        onChange={setMode}
        options={[
          { id: "view", label: "View", icon: Eye },
          { id: "edit", label: "Edit", icon: Pencil, disabled: true },
          ...(hasService ? [{ id: "search" as const, label: "Search", icon: ScanSearch }] : []),
          { id: "inference", label: "Inference", icon: BrainCircuit },
        ]}
      />
      {searching && <VectorControls />}
      {mode === "inference" && <InferenceControls />}
    </div>
  );
}
