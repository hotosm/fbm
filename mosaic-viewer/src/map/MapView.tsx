import "maplibre-gl/dist/maplibre-gl.css";

import { Map as MapLibre, type MapMouseEvent, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { useEffect, useRef } from "react";

import { lat, lon, MIN_ZOOM, ZOOM } from "@/core/tile";
import { layerKey, type PaneLayer } from "@/state/layers";
import { type Camera } from "@/state/session";

import { installTileProtocol, tileUrl } from "./protocol";

// Vite prebundles maplibre-gl, which breaks its default worker lookup; naming the worker file lets Vite emit and serve it
setWorkerUrl(workerUrl);
installTileProtocol();

const OSM = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";

export interface MapViewProps {
  readonly layers: readonly PaneLayer[];
  readonly projectId: number | null;
  readonly oamUrl: string | undefined;
  readonly footprint: readonly (readonly [number, number])[];
  readonly camera: Camera;
  readonly onCamera: (c: Camera) => void;
  readonly onClick: (lat: number, lon: number) => void;
}

const sourceId = (key: string): string => `src:${key}`;

function rect([x, y]: readonly [number, number]): number[][] {
  return [
    [lon(x), lat(y)],
    [lon(x + 1), lat(y)],
    [lon(x + 1), lat(y + 1)],
    [lon(x), lat(y + 1)],
    [lon(x), lat(y)],
  ];
}

// one MapLibre map showing a stack of layers. Layers are reconciled by key, so toggling visibility or opacity never reloads tiles
export function MapView(props: MapViewProps): React.JSX.Element {
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<MapLibre | null>(null);
  const applied = useRef("");
  const ready = useRef(false);
  const latest = useRef(props);
  useEffect(() => {
    latest.current = props;
  });

  useEffect(() => {
    if (!host.current) return;
    const m = new MapLibre({
      container: host.current,
      style: {
        version: 8,
        sources: {},
        layers: [{ id: "bg", type: "background", paint: { "background-color": "#0b0d10" } }],
      },
      center: [props.camera.lon, props.camera.lat],
      zoom: props.camera.zoom,
      maxZoom: 22,
      attributionControl: { compact: true },
    });
    map.current = m;
    m.once("load", () => {
      ready.current = true;
    });
    m.on("moveend", (e) => {
      // only user gestures drive the shared camera; programmatic jumps from other panes carry no originalEvent
      if ((e as { originalEvent?: unknown }).originalEvent === undefined) return;
      const c = m.getCenter();
      latest.current.onCamera({ lat: c.lat, lon: c.lng, zoom: m.getZoom() });
    });
    m.on("click", (e: MapMouseEvent) => {
      latest.current.onClick(e.lngLat.lat, e.lngLat.lng);
    });
    return () => {
      m.remove();
      map.current = null;
      applied.current = "";
      ready.current = false;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- the map is created once; later camera changes go through the effect below

  // follow the shared camera when another pane moved it
  const { camera, layers, projectId, oamUrl, footprint } = props;
  useEffect(() => {
    const m = map.current;
    if (!m) return;
    const c = m.getCenter();
    if (
      Math.abs(c.lat - camera.lat) > 1e-9 ||
      Math.abs(c.lng - camera.lon) > 1e-9 ||
      Math.abs(m.getZoom() - camera.zoom) > 1e-6
    ) {
      m.jumpTo({ center: [camera.lon, camera.lat], zoom: camera.zoom });
    }
  }, [camera.lat, camera.lon, camera.zoom]);

  useEffect(() => {
    const m = map.current;
    if (!m) return;
    const sync = (): void => {
      const signature = `${projectId}|${oamUrl}|${layers.map((l) => layerKey(l.spec)).join(",")}`;
      if (signature !== applied.current) {
        applied.current = signature;
        for (const l of m.getStyle().layers) if (l.id !== "bg") m.removeLayer(l.id);
        for (const id of Object.keys(m.getStyle().sources)) m.removeSource(id);
        if (projectId !== null) {
          m.addSource("footprint", {
            type: "geojson",
            data: {
              type: "Feature",
              properties: {},
              geometry: { type: "MultiPolygon", coordinates: footprint.map((t) => [rect(t)]) },
            },
          });
        }
        for (const l of layers) {
          const key = layerKey(l.spec);
          const id = sourceId(key);
          if (l.spec.kind === "osm")
            m.addSource(id, {
              type: "raster",
              tiles: [OSM],
              tileSize: 256,
              maxzoom: 19,
              attribution: "© OpenStreetMap",
            });
          else if (l.spec.kind === "oam") {
            if (!oamUrl) continue;
            m.addSource(id, {
              type: "raster",
              tiles: [oamUrl],
              tileSize: 256,
              maxzoom: 22,
              attribution: "© OpenAerialMap",
            });
          } else {
            if (projectId === null) continue;
            // dataset tiles are z19; coarser ones down to MIN_ZOOM are composited from them, MapLibre overzooms beyond z19, and the footprint stands in below MIN_ZOOM
            m.addSource(id, {
              type: "raster",
              tiles: [tileUrl(key, projectId)],
              tileSize: 256,
              minzoom: MIN_ZOOM,
              maxzoom: ZOOM,
            });
          }
          m.addLayer({ id: `lyr:${key}`, type: "raster", source: id, paint: { "raster-fade-duration": 0 } });
        }
        if (projectId !== null) {
          m.addLayer({
            id: "footprint-fill",
            type: "fill",
            source: "footprint",
            maxzoom: MIN_ZOOM,
            paint: { "fill-color": "#3b82f6", "fill-opacity": 0.35, "fill-antialias": false },
          });
        }
      }
      for (const l of layers) {
        const id = `lyr:${layerKey(l.spec)}`;
        if (!m.getLayer(id)) continue;
        m.setLayoutProperty(id, "visibility", l.visible ? "visible" : "none");
        m.setPaintProperty(id, "raster-opacity", l.opacity);
      }
    };
    // isStyleLoaded() is false whenever tiles are in flight, so it cannot gate changes; only the first load needs waiting for
    if (ready.current) sync();
    else m.once("load", sync);
  }, [layers, projectId, oamUrl, footprint]);

  // maplibre-gl.css gives the map element `position: relative`, which would beat an `absolute` class on it, so a wrapper does the sizing
  return (
    <div className="absolute inset-0">
      <div ref={host} className="size-full" />
    </div>
  );
}
