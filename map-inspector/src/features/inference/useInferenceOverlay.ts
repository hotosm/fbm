import type { FeatureCollection } from "geojson";
import { type GeoJSONSource, type Map as MapLibre } from "maplibre-gl";
import { useEffect, useRef } from "react";

import { cellPolygon } from "@/core/inference";

import { engine } from "./engine";
import { type InferenceLayer, useInference } from "./store";

// ids start with `overlay:` so the map keeps them above the raster layers
const JOBS = "overlay:inference-jobs";
const src = (i: number): string => `overlay:inference-${i}`;

const setData = (m: MapLibre, id: string, data: FeatureCollection): void => {
  void m.getSource<GeoJSONSource>(id)?.setData(data);
};

// every configuration's buildings as a GeoJSON layer (outline and a light fill in its colour), and the outlines of the cells queued
// (grey) and running (yellow). Pass null to take it all off the map
export function useInferenceOverlay(map: MapLibre | null): void {
  const layers = useInference((s) => s.layers);
  const jobs = useInference((s) => s.jobs);
  // map source index per layer key, and the data version each source holds
  const mounted = useRef(new Map<string, { index: number; version: number }>());

  useEffect(() => {
    engine.attach(map);
    engine.setActive(map !== null);
    if (!map) return;
    const own = mounted.current;
    map.addSource(JOBS, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    map.addLayer({
      id: JOBS,
      type: "line",
      source: JOBS,
      paint: {
        "line-color": ["match", ["get", "state"], "running", "#facc15", "#94a3b8"],
        "line-width": ["match", ["get", "state"], "running", 2, 1],
        "line-dasharray": [2, 2],
      },
    });
    return () => {
      engine.setActive(false);
      engine.attach(null);
      const ids = [JOBS, ...[...own.values()].flatMap(({ index }) => [`${src(index)}:fill`, `${src(index)}:line`])];
      for (const id of ids) if (map.getLayer(id)) map.removeLayer(id);
      for (const id of [JOBS, ...[...own.values()].map(({ index }) => src(index))])
        if (map.getSource(id)) map.removeSource(id);
      own.clear();
    };
  }, [map]);

  useEffect(() => {
    if (!map) return;
    setData(map, JOBS, {
      type: "FeatureCollection",
      features: jobs.map((j) => ({
        type: "Feature",
        properties: { state: j.state },
        geometry: { type: "Polygon", coordinates: cellPolygon(j, j.stride) },
      })),
    });
  }, [map, jobs]);

  useEffect(() => {
    if (!map) return;
    const own = mounted.current;
    layers.forEach((l: InferenceLayer) => {
      let m = own.get(l.key);
      if (!m) {
        m = { index: own.size, version: 0 };
        own.set(l.key, m);
        const id = src(m.index);
        map.addSource(id, { type: "geojson", data: { type: "FeatureCollection", features: [] } });
        // below the job outlines, above everything else
        map.addLayer(
          { id: `${id}:fill`, type: "fill", source: id, paint: { "fill-color": l.color, "fill-opacity": 0.18 } },
          JOBS,
        );
        map.addLayer(
          { id: `${id}:line`, type: "line", source: id, paint: { "line-color": l.color, "line-width": 1.6 } },
          JOBS,
        );
      }
      const id = src(m.index);
      if (m.version !== l.version) {
        m.version = l.version;
        setData(map, id, engine.collection(l.key));
      }
      for (const part of ["fill", "line"])
        map.setLayoutProperty(`${id}:${part}`, "visibility", l.visible ? "visible" : "none");
    });
  }, [map, layers]);
}
