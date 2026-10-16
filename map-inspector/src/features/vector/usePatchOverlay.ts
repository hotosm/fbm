import type { FeatureCollection } from "geojson";
import { type ExpressionSpecification, type GeoJSONSource, type Map as MapLibre } from "maplibre-gl";
import { useEffect } from "react";

import { gridLines, type Mark, patchAt, patchPolygons, scoredPolygons } from "@/core/patches";
import { useSession } from "@/state/session";
import { useVector } from "@/state/vectorSearch";

const GRID_MIN_ZOOM = 18;
const EMPTY: FeatureCollection = { type: "FeatureCollection", features: [] };

// ids start with `overlay:` so the map keeps them above the raster layers
const GRID = "overlay:grid";
const MARKS = "overlay:marks";
const HOVER = "overlay:hover";
const FOCUS = "overlay:focus";

const setData = (m: MapLibre, id: string, data: FeatureCollection): void => {
  void m.getSource<GeoJSONSource>(id)?.setData(data);
};

// the patch grid, the patches marked positive / negative, the ones a click on a result points at, and the patch under the cursor; a click on
// the map marks the patch under it (positive, then negative, then not at all). Pass null to take it all off the map
export function usePatchOverlay(map: MapLibre | null): void {
  const positives = useVector((s) => s.positives);
  const negatives = useVector((s) => s.negatives);
  const focus = useVector((s) => s.focus);
  const projectId = useSession((s) => s.projectId);

  // the sources and layers, once per map
  useEffect(() => {
    if (!map) return;
    map.addSource(GRID, { type: "geojson", data: EMPTY });
    map.addSource(MARKS, { type: "geojson", data: EMPTY });
    map.addSource(HOVER, { type: "geojson", data: EMPTY });
    map.addSource(FOCUS, { type: "geojson", data: EMPTY });
    map.addLayer({
      id: GRID,
      type: "line",
      source: GRID,
      paint: {
        "line-color": "#ffffff",
        "line-opacity": ["case", ["get", "tile"], 0.55, 0.22],
        "line-width": ["case", ["get", "tile"], 1.4, 0.7],
      },
    });
    const kind: ExpressionSpecification = [
      "match",
      ["get", "kind"],
      "positive",
      "#34d399",
      "negative",
      "#f87171",
      "#facc15",
    ];
    map.addLayer({
      id: `${MARKS}:fill`,
      type: "fill",
      source: MARKS,
      paint: { "fill-color": kind, "fill-opacity": 0.32 },
    });
    map.addLayer({ id: `${MARKS}:line`, type: "line", source: MARKS, paint: { "line-color": kind, "line-width": 2 } });
    // the outline of a matched patch goes from red to green with how well it matched (probability 0.5 to 1); the square is not filled
    map.addLayer({
      id: FOCUS,
      type: "line",
      source: FOCUS,
      paint: {
        "line-width": 3,
        "line-color": ["interpolate", ["linear"], ["get", "score"], 0.5, "#ef4444", 0.75, "#f59e0b", 1, "#22c55e"],
      },
    });
    map.addLayer({ id: HOVER, type: "line", source: HOVER, paint: { "line-color": "#ffffff", "line-width": 2 } });
    return () => {
      for (const id of [HOVER, FOCUS, `${MARKS}:line`, `${MARKS}:fill`, GRID])
        if (map.getLayer(id)) map.removeLayer(id);
      for (const id of [HOVER, FOCUS, MARKS, GRID]) if (map.getSource(id)) map.removeSource(id);
    };
  }, [map]);

  // the grid follows the view; it is only drawn close enough for the patches to be told apart
  useEffect(() => {
    if (!map) return;
    const refresh = (): void => {
      if (map.getZoom() < GRID_MIN_ZOOM) {
        setData(map, GRID, EMPTY);
        return;
      }
      const b = map.getBounds();
      setData(
        map,
        GRID,
        gridLines({ west: b.getWest(), south: b.getSouth(), east: b.getEast(), north: b.getNorth() }) ?? EMPTY,
      );
    };
    refresh();
    map.on("moveend", refresh);
    return () => {
      map.off("moveend", refresh);
    };
  }, [map]);

  useEffect(() => {
    if (!map) return;
    const patches: Mark[] = [
      ...positives.map((patch): Mark => ({ patch, kind: "positive" })),
      ...negatives.map((patch): Mark => ({ patch, kind: "negative" })),
    ];
    setData(map, MARKS, patchPolygons(patches));
  }, [map, positives, negatives]);

  useEffect(() => {
    if (map) setData(map, FOCUS, scoredPolygons(focus));
  }, [map, focus]);

  // marking with the mouse
  useEffect(() => {
    if (!map || projectId === null) return;
    const canvas = map.getCanvas();
    canvas.style.cursor = "crosshair";
    const onClick = (e: { lngLat: { lat: number; lng: number } }): void => {
      if (map.getZoom() < GRID_MIN_ZOOM) return;
      useVector.getState().cycle(patchAt(projectId, e.lngLat.lat, e.lngLat.lng));
    };
    const onMove = (e: { lngLat: { lat: number; lng: number } }): void => {
      if (map.getZoom() < GRID_MIN_ZOOM) {
        setData(map, HOVER, EMPTY);
        return;
      }
      setData(map, HOVER, patchPolygons([{ patch: patchAt(projectId, e.lngLat.lat, e.lngLat.lng), kind: "focus" }]));
    };
    const onLeave = (): void => {
      setData(map, HOVER, EMPTY);
    };
    map.on("click", onClick);
    map.on("mousemove", onMove);
    canvas.addEventListener("mouseleave", onLeave);
    return () => {
      canvas.style.cursor = "";
      map.off("click", onClick);
      map.off("mousemove", onMove);
      canvas.removeEventListener("mouseleave", onLeave);
      setData(map, HOVER, EMPTY);
    };
  }, [map, projectId]);
}
