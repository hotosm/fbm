import { LayerPanel } from "@/features/layers/LayerPanel";
import { type ProjectMap } from "@/features/project/useProjectMap";
import { MapView } from "@/map/MapView";
import { useSession } from "@/state/session";

// one map with the layer rail: the everyday view for looking at a project's data and a model's output
export function ExploreView({ pm }: { pm: ProjectMap }): React.JSX.Element {
  const projectId = useSession((s) => s.projectId);
  const layers = useSession((s) => s.layers);
  const camera = useSession((s) => s.camera);
  const setCamera = useSession((s) => s.setCamera);

  return (
    <main className="relative min-h-0 flex-1">
      <MapView layers={layers} projectId={projectId} oamUrl={pm.oamUrl} camera={camera} onCamera={setCamera} />
      <div className="absolute right-0 top-1/2 z-10 -translate-y-1/2">
        <LayerPanel />
      </div>
    </main>
  );
}
