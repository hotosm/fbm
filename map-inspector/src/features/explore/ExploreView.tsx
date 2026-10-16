import { type Map as MapLibre } from "maplibre-gl";
import { useEffect, useState } from "react";

import { LayerPanel } from "@/features/layers/LayerPanel";
import { type ProjectMap } from "@/features/project/useProjectMap";
import { ResultStrip } from "@/features/vector/ResultStrip";
import { usePatchOverlay } from "@/features/vector/usePatchOverlay";
import { MapView } from "@/map/MapView";
import { useSession } from "@/state/session";
import { useVector } from "@/state/vectorSearch";

import { ExploreBar } from "./ExploreBar";

// one map with the layer rail: the everyday view for looking at a project's data and a model's output. The bar above it switches to
// searching the dataset by example, where the patch grid is on the map and a click on a patch marks it
export function ExploreView({ pm }: { pm: ProjectMap }): React.JSX.Element {
  const projectId = useSession((s) => s.projectId);
  const layers = useSession((s) => s.layers);
  const camera = useSession((s) => s.camera);
  const setCamera = useSession((s) => s.setCamera);
  const mode = useSession((s) => s.exploreMode);
  const [map, setMap] = useState<MapLibre | null>(null);
  const hasService = useVector((s) => s.api !== null);
  const searching = mode === "search" && hasService;
  usePatchOverlay(searching ? map : null);

  const init = useVector((s) => s.init);
  useEffect(() => {
    if (!searching) return;
    void init();
  }, [searching, init]);

  return (
    <main className="flex min-h-0 flex-1 flex-col">
      <ExploreBar />
      {searching && <ResultStrip />}
      <div className="relative min-h-0 flex-1">
        <MapView
          layers={layers}
          projectId={projectId}
          oamUrl={pm.oamUrl}
          camera={camera}
          onCamera={setCamera}
          onMap={setMap}
        />
        <div className="absolute right-0 top-1/2 z-10 -translate-y-1/2">
          <LayerPanel />
        </div>
      </div>
    </main>
  );
}
