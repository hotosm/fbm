import { useCallback, useEffect, useMemo, useState } from "react";

import { MIN_ZOOM } from "@/core/tile";
import { oamTileUrl } from "@/sources/oam";
import { type ProjectInfo } from "@/sources/types";
import { useSession } from "@/state/session";

export interface ProjectMap {
  readonly project: ProjectInfo | undefined;
  // slippy-map template of the project's source imagery, ready for the map
  readonly oamUrl: string | undefined;
  // z19 tiles of the project, drawn as its outline while the map is zoomed out past the data
  readonly footprint: readonly (readonly [number, number])[];
  // select a project and fly to its centre
  readonly pick: (id: number) => Promise<void>;
}

// what every view that shows one project needs: its details, its footprint, and a way to move to it. A project is also opened by default
export function useProjectMap(): ProjectMap {
  const dataset = useSession((s) => s.dataset);
  const projects = useSession((s) => s.projects);
  const projectId = useSession((s) => s.projectId);
  const selectProject = useSession((s) => s.selectProject);
  const [loaded, setLoaded] = useState<{ projectId: number; xy: ProjectMap["footprint"] } | null>(null);

  const project = useMemo(() => projects.find((p) => p.id === projectId), [projects, projectId]);

  useEffect(() => {
    if (!dataset || projectId === null) return;
    let live = true;
    void dataset.tileXY(projectId).then((xy) => {
      if (live) setLoaded({ projectId, xy });
    });
    return () => {
      live = false;
    };
  }, [dataset, projectId]);
  // belongs to one project; showing it only while that project is selected means no effect has to clear it
  const footprint = loaded?.projectId === projectId ? loaded.xy : [];

  const pick = useCallback(
    async (id: number) => {
      if (!dataset) return;
      const xy = await dataset.tileXY(id);
      const cx = xy.reduce((a, t) => a + t[0], 0) / xy.length + 0.5;
      const cy = xy.reduce((a, t) => a + t[1], 0) / xy.length + 0.5;
      const n = 2 ** 19;
      selectProject(id, {
        lon: (cx / n) * 360 - 180,
        lat: (Math.atan(Math.sinh(Math.PI * (1 - (2 * cy) / n))) * 180) / Math.PI,
        zoom: MIN_ZOOM + 1, // one level above the coarsest dataset zoom, so the first view is data but cheap to composite
      });
    },
    [dataset, selectProject],
  );

  // a shared link with a project but no camera still lands on the project, and with no project at all the largest one opens
  useEffect(() => {
    const { projectId: id, camera: c } = useSession.getState();
    const first = projects[0];
    const known = id !== null && projects.some((p) => p.id === id);
    if (known && c.zoom === 2) void pick(id);
    else if (!known && first) void pick(first.id); // nothing remembered or linked (or it is gone): start on the largest
  }, [projects]); // eslint-disable-line react-hooks/exhaustive-deps

  const oamUrl = project?.imageryUrl ? oamTileUrl(project.imageryUrl) : undefined;
  return { project, oamUrl, footprint, pick };
}
