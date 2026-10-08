import { useCallback, useEffect, useMemo, useState } from "react";

import { MIN_ZOOM, TILE_PX, toTile } from "@/core/tile";
import { BuildingInspector, type Picked } from "@/features/inspector/BuildingInspector";
import { LayerPanel } from "@/features/layers/LayerPanel";
import { TopBar } from "@/features/topbar/TopBar";
import { MapView } from "@/map/MapView";
import { cachedGt, useRegisterSources } from "@/map/useRegisterSources";
import { oamTileUrl } from "@/sources/oam";
import { useSession } from "@/state/session";
import { useUrlState } from "@/state/urlState";

export function App(): React.JSX.Element {
  const s = useSession();
  const { dataset, predictions, predictionList, projectId, projects, layers, camera } = s;
  const [loadedFootprint, setLoadedFootprint] = useState<{
    projectId: number;
    xy: readonly (readonly [number, number])[];
  } | null>(null);
  const [pickedAt, setPickedAt] = useState<{ projectId: number; picked: Picked } | null>(null);

  useEffect(() => {
    void s.init();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useRegisterSources(dataset, predictions, predictionList);
  useUrlState();

  const project = useMemo(() => projects.find((p) => p.id === projectId), [projects, projectId]);
  useEffect(() => {
    if (!dataset || projectId === null) return;
    let live = true;
    void dataset.tileXY(projectId).then((xy) => {
      if (live) setLoadedFootprint({ projectId, xy });
    });
    return () => {
      live = false;
    };
  }, [dataset, projectId]);
  // both belong to one project; showing them only while it is selected means no effect has to clear them
  const footprint = loadedFootprint?.projectId === projectId ? loadedFootprint.xy : [];
  const picked = pickedAt?.projectId === projectId ? pickedAt.picked : null;

  const pick = useCallback(
    async (id: number) => {
      if (!dataset) return;
      const xy = await dataset.tileXY(id);
      const cx = xy.reduce((a, t) => a + t[0], 0) / xy.length + 0.5;
      const cy = xy.reduce((a, t) => a + t[1], 0) / xy.length + 0.5;
      const n = 2 ** 19;
      s.selectProject(id, {
        lon: (cx / n) * 360 - 180,
        lat: (Math.atan(Math.sinh(Math.PI * (1 - (2 * cy) / n))) * 180) / Math.PI,
        zoom: MIN_ZOOM + 1, // one level above the coarsest dataset zoom, so the first view is data but cheap to composite
      });
    },
    [dataset], // eslint-disable-line react-hooks/exhaustive-deps
  );

  // a shared link with a project but no camera still lands on the project, and with no project at all the largest one opens
  useEffect(() => {
    const { projectId: id, camera: c } = useSession.getState();
    const first = projects[0];
    const known = id !== null && projects.some((p) => p.id === id);
    if (known && c.zoom === 2) void pick(id);
    else if (!known && first) void pick(first.id); // nothing remembered or linked (or it is gone): start on the largest
  }, [projects]); // eslint-disable-line react-hooks/exhaustive-deps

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
    <div className="flex h-full flex-col overflow-hidden">
      <TopBar onPickProject={(id) => void pick(id)} />
      <main className="relative min-h-0 flex-1">
        <MapView
          layers={layers}
          projectId={projectId}
          oamUrl={project?.imageryUrl ? oamTileUrl(project.imageryUrl) : undefined}
          footprint={footprint}
          camera={camera}
          onCamera={s.setCamera}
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
    </div>
  );
}
