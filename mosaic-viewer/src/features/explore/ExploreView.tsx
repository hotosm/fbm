import { useCallback, useState } from "react";

import { TILE_PX, toTile } from "@/core/tile";
import { BuildingInspector, type Picked } from "@/features/inspector/BuildingInspector";
import { LayerPanel } from "@/features/layers/LayerPanel";
import { type ProjectMap } from "@/features/project/useProjectMap";
import { MapView } from "@/map/MapView";
import { cachedGt } from "@/map/useRegisterSources";
import { useSession } from "@/state/session";

// one map with the layer rail: the everyday view for looking at a project's data and a model's output
export function ExploreView({ pm }: { pm: ProjectMap }): React.JSX.Element {
  const dataset = useSession((s) => s.dataset);
  const projectId = useSession((s) => s.projectId);
  const layers = useSession((s) => s.layers);
  const camera = useSession((s) => s.camera);
  const setCamera = useSession((s) => s.setCamera);
  const [pickedAt, setPickedAt] = useState<{ projectId: number; picked: Picked } | null>(null);
  // belongs to one project, so it is shown only while that project is selected
  const picked = pickedAt?.projectId === projectId ? pickedAt.picked : null;

  const onClick = useCallback(
    async (lat: number, lon: number) => {
      if (!dataset || projectId === null) return;
      const t = toTile(lat, lon);
      const x = Math.floor(t.x),
        y = Math.floor(t.y);
      const gt = cachedGt.get(dataset) ?? dataset.groundTruth;
      const tile = await gt.getTile({ projectId, x, y });
      const px = Math.floor((t.x - x) * TILE_PX),
        py = Math.floor((t.y - y) * TILE_PX);
      const idx = tile?.kind === "label" ? tile.data[py * tile.size + px] : 0;
      setPickedAt({
        projectId,
        picked: {
          lat,
          lon,
          tileId: `OAM-${x}-${y}-19`,
          building: tile?.kind === "label" && idx ? (tile.buildings[idx - 1] ?? null) : null,
        },
      });
    },
    [dataset, projectId],
  );

  return (
    <main className="relative min-h-0 flex-1">
      <MapView
        layers={layers}
        projectId={projectId}
        oamUrl={pm.oamUrl}
        footprint={pm.footprint}
        camera={camera}
        onCamera={setCamera}
        onClick={(lat, lon) => void onClick(lat, lon)}
      />
      <div className="absolute right-0 top-3 z-10">
        <LayerPanel />
      </div>
      {picked && (
        <div className="absolute bottom-6 right-3 z-10">
          <BuildingInspector
            picked={picked}
            onClose={() => {
              setPickedAt(null);
            }}
          />
        </div>
      )}
    </main>
  );
}
