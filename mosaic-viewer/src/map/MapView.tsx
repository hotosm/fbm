import "maplibre-gl/dist/maplibre-gl.css";

import type { Feature } from "geojson";
import {
  type GeoJSONSource,
  Map as MapLibre,
  type MapMouseEvent,
  type RasterSourceSpecification,
  setWorkerUrl,
} from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { useEffect, useRef } from "react";

import { lat, lon, MIN_ZOOM, ZOOM } from "@/core/tile";
import { layerKey, type LayerSpec, type PaneLayer } from "@/state/layers";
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

// the raster source a layer is drawn from, or null while it has nothing to draw (no project yet, or no imagery for the project)
function sourceFor(
  spec: LayerSpec,
  projectId: number | null,
  oamUrl: string | undefined,
): RasterSourceSpecification | null {
  switch (spec.kind) {
    case "osm":
      return { type: "raster", tiles: [OSM], tileSize: 256, maxzoom: 19, attribution: "© OpenStreetMap" };
    case "oam":
      return oamUrl
        ? { type: "raster", tiles: [oamUrl], tileSize: 256, maxzoom: 22, attribution: "© OpenAerialMap" }
        : null;
    default:
      // dataset tiles are z19; coarser ones down to MIN_ZOOM are composited from them, MapLibre overzooms beyond z19, and the
      // footprint stands in below MIN_ZOOM
      return projectId === null
        ? null
        : {
            type: "raster",
            tiles: [tileUrl(layerKey(spec), projectId)],
            tileSize: 256,
            minzoom: MIN_ZOOM,
            maxzoom: ZOOM,
          };
  }
}

interface Part {
  readonly layer: PaneLayer;
  readonly key: string; // also the id the map knows this part by
  readonly source: RasterSourceSpecification;
  readonly opacity: (layerOpacity: number) => number;
}

// what the map mounts for one layer: usually a single raster layer, but the veil over missing tiles is two. Black stripes follow the
// opacity slider directly, and a solid black fill underneath is raised to the fourth power of it, so it is invisible while the stripes
// show and takes over only near the maximum, where the whole veil ends up completely black
function partsFor(layer: PaneLayer, projectId: number | null, oamUrl: string | undefined): Part[] {
  const source = sourceFor(layer.spec, projectId, oamUrl);
  if (!source) return [];
  const key = layerKey(layer.spec);
  const stripes: Part = { layer, key, source, opacity: (o) => o };
  if (layer.spec.kind !== "coverage" || projectId === null) return [stripes];
  const solidKey = `${key}~solid`;
  return [
    { layer, key: solidKey, source: { ...source, tiles: [tileUrl(solidKey, projectId)] }, opacity: (o) => o ** 4 },
    stripes,
  ];
}

const footprintData = (footprint: MapViewProps["footprint"]): Feature => ({
  type: "Feature",
  properties: {},
  geometry: { type: "MultiPolygon", coordinates: footprint.map((t) => [rect(t)]) },
});

// one MapLibre map showing a stack of layers. Layers are reconciled one by one against what is already on the map, so toggling visibility or opacity never reloads tiles, and replacing one layer (another channel, another model) leaves the others, basemap included, alone
export function MapView(props: MapViewProps): React.JSX.Element {
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<MapLibre | null>(null);
  // layer key -> the source it was added with; a layer is rebuilt only when its source changes
  const mounted = useRef(new Map<string, string>());
  const footprintShown = useRef<MapViewProps["footprint"] | null>(null);
  const ready = useRef(false);
  const latest = useRef(props);
  useEffect(() => {
    latest.current = props;
  });

  useEffect(() => {
    if (!host.current) return;
    const layersMounted = mounted.current; // the Map itself never changes, only what is in it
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
    m.on("move", (e) => {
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
      layersMounted.clear();
      footprintShown.current = null;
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
      const wanted = layers.flatMap((layer) =>
        partsFor(layer, projectId, oamUrl).map((part) => ({ ...part, token: JSON.stringify(part.source) })),
      );
      const tokens = new Map(wanted.map((w) => [w.key, w.token]));
      let restack = false;

      for (const [key, token] of mounted.current) {
        if (tokens.get(key) === token) continue;
        m.removeLayer(`lyr:${key}`);
        m.removeSource(sourceId(key));
        mounted.current.delete(key);
      }
      for (const { key, source, token } of wanted) {
        if (mounted.current.has(key)) continue;
        m.addSource(sourceId(key), source);
        m.addLayer({ id: `lyr:${key}`, type: "raster", source: sourceId(key), paint: { "raster-fade-duration": 0 } });
        mounted.current.set(key, token);
        restack = true;
      }

      // the project's outline, shown below the data's zooms; its data follows the project, the layer stays
      if (projectId === null) {
        if (m.getLayer("footprint-fill")) m.removeLayer("footprint-fill");
        if (m.getSource("footprint")) m.removeSource("footprint");
        footprintShown.current = null;
      } else {
        const source = m.getSource<GeoJSONSource>("footprint");
        if (!source) {
          m.addSource("footprint", { type: "geojson", data: footprintData(footprint) });
          m.addLayer({
            id: "footprint-fill",
            type: "fill",
            source: "footprint",
            maxzoom: MIN_ZOOM,
            paint: { "fill-color": "#3b82f6", "fill-opacity": 0.35, "fill-antialias": false },
          });
          footprintShown.current = footprint;
        } else if (footprintShown.current !== footprint) {
          void source.setData(footprintData(footprint));
          footprintShown.current = footprint;
        }
      }

      // new layers land on top, so restack bottom to top in the order asked for, with the outline last
      if (restack) {
        for (const { key } of wanted) m.moveLayer(`lyr:${key}`);
        if (m.getLayer("footprint-fill")) m.moveLayer("footprint-fill");
      }
      for (const { layer, key, opacity } of wanted) {
        m.setLayoutProperty(`lyr:${key}`, "visibility", layer.visible ? "visible" : "none");
        m.setPaintProperty(`lyr:${key}`, "raster-opacity", opacity(layer.opacity));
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
