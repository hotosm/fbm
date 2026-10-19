import { useEffect } from "react";

import { useSession } from "./session";

// the project and camera live in the URL hash, so a view can be shared or reloaded: #p=<project>&c=<lat>,<lon>,<zoom>
export function useUrlState(): void {
  useEffect(() => {
    const h = new URLSearchParams(location.hash.slice(1));
    const c = h.get("c")?.split(",").map(Number);
    const p = Number(h.get("p"));
    const s = useSession.getState();
    const [la, lo, z] = c ?? [];
    if (la !== undefined && lo !== undefined && z !== undefined && [la, lo, z].every(Number.isFinite))
      s.setCamera({ lat: la, lon: lo, zoom: z });
    if (Number.isFinite(p) && p > 0) s.selectProject(p);
    if (h.get("v") === "compare") s.setView("compare");
    const m = h.get("m");
    if (m === "search" || m === "inference") s.setExploreMode(m);

    // a hash edited by hand in the address bar is read like a fresh link; replaceState below never fires hashchange
    const reload = (): void => {
      location.reload();
    };
    addEventListener("hashchange", reload);

    let timer: ReturnType<typeof setTimeout> | undefined;
    const unsubscribe = useSession.subscribe(({ projectId, camera, view, exploreMode }) => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        const next = new URLSearchParams();
        if (view !== "explore") next.set("v", view);
        if (view === "explore" && (exploreMode === "search" || exploreMode === "inference")) next.set("m", exploreMode);
        if (projectId !== null) next.set("p", String(projectId));
        next.set("c", [camera.lat.toFixed(6), camera.lon.toFixed(6), camera.zoom.toFixed(2)].join(","));
        history.replaceState(null, "", `#${next.toString()}`);
      }, 300);
    });
    return () => {
      removeEventListener("hashchange", reload);
      clearTimeout(timer);
      unsubscribe();
    };
  }, []);
}
