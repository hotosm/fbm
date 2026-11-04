import "maplibre-gl/dist/maplibre-gl.css";

import { type LngLat, Map as MapLibre, Popup, type RasterSourceSpecification, setWorkerUrl } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { useEffect, useRef } from "react";

import { idsAt } from "@/core/pick";
import { MAX_VECTOR_ZOOM, MIN_ZOOM, TILE_PX, toTile, ZOOM } from "@/core/tile";
import { isVector, layerKey, type LayerSpec, type PaneLayer } from "@/state/layers";
import { type Camera } from "@/state/session";

import { installTileProtocol, registeredSource, tileUrl } from "./protocol";

// Vite prebundles maplibre-gl, which breaks its default worker lookup; naming the worker file lets Vite emit and serve it
setWorkerUrl(workerUrl);
installTileProtocol();

// OpenStreetMap France's mirror of the standard style. tile.openstreetmap.org answers pages on some domains, hot-map.heimdal.dev among
// them, with an "Access blocked" tile instead of the map, so the street map is served from here, over its three hosts
const OSM = ["a", "b", "c"].map((s) => `https://${s}.tile.openstreetmap.fr/osmfr/{z}/{x}/{y}.png`);

export interface MapViewProps {
  readonly layers: readonly PaneLayer[];
  readonly projectId: number | null;
  readonly oamUrl: string | undefined;
  readonly camera: Camera;
  readonly onCamera: (c: Camera) => void;
  // the map once it exists (and null when it is gone), for views that draw their own sources on it; their layers are named `overlay:...`
  readonly onMap?: (m: MapLibre | null) => void;
}

const sourceId = (key: string): string => `src:${key}`;

// the raster source a layer is drawn from, or null while it has nothing to draw (no project yet, or no imagery for the project)
function sourceFor(
  spec: LayerSpec,
  projectId: number | null,
  oamUrl: string | undefined,
): RasterSourceSpecification | null {
  switch (spec.kind) {
    case "osm":
      return {
        type: "raster",
        tiles: OSM,
        tileSize: 256,
        maxzoom: 20,
        attribution: "© OpenStreetMap contributors, tiles by OpenStreetMap France",
      };
    case "oam":
      return oamUrl
        ? { type: "raster", tiles: [oamUrl], tileSize: 256, maxzoom: 22, attribution: "© OpenAerialMap" }
        : null;
    default:
      // dataset tiles are z19; coarser ones down to MIN_ZOOM are composited from them, MapLibre overzooms beyond z19, and below
      // MIN_ZOOM there is nothing of the dataset to draw
      return projectId === null
        ? null
        : {
            type: "raster",
            tiles: [tileUrl(layerKey(spec), projectId)],
            tileSize: 256,
            minzoom: MIN_ZOOM,
            // ground truth and predicted polygons are geometry, drawn afresh at every zoom down to the map's last; the rest are z19
            // rasters enlarged past it
            maxzoom: isVector(spec) ? MAX_VECTOR_ZOOM : ZOOM,
          };
  }
}

// the ids of the labels (the ground-truth layers that are shown) under a click, as a popup; clicking an id copies it. Search mode has its
// own clicks on the map, so there is none here then
async function showLabelIds(
  m: MapLibre,
  at: LngLat,
  props: MapViewProps,
  popup: { current: Popup | null },
): Promise<void> {
  popup.current?.remove();
  if (props.projectId === null || m.getStyle().layers.some((l) => l.id.startsWith("overlay:"))) return;
  const { x, y } = toTile(at.lat, at.lng);
  const key = { projectId: props.projectId, x: Math.floor(x), y: Math.floor(y) };
  const rows: { label: string; id: number }[] = [];
  for (const layer of props.layers) {
    if (!layer.visible || layer.spec.kind !== "gt") continue;
    const source = registeredSource(layerKey(layer.spec));
    const tile = source ? await source.getTile(key) : null;
    if (source && tile?.kind === "vector") {
      for (const id of idsAt(tile, (x - key.x) * TILE_PX, (y - key.y) * TILE_PX))
        rows.push({ label: source.label, id });
    }
  }
  if (rows.length === 0) return;
  const box = document.createElement("div");
  box.style.cssText = "font: 12px/1.5 ui-monospace, monospace; color: #111; cursor: pointer;";
  for (const { label, id } of rows) {
    const line = document.createElement("div");
    line.textContent = `${label}: ${id}`;
    line.title = "Click to copy the id";
    line.onclick = () => void navigator.clipboard.writeText(String(id));
    box.appendChild(line);
  }
  popup.current = new Popup({ closeButton: false, maxWidth: "360px" }).setLngLat(at).setDOMContent(box).addTo(m);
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

// one MapLibre map showing a stack of layers. Layers are reconciled one by one against what is already on the map, so toggling visibility or opacity never reloads tiles, and replacing one layer (another channel, another model) leaves the others, basemap included, alone
export function MapView(props: MapViewProps): React.JSX.Element {
  const host = useRef<HTMLDivElement>(null);
  const map = useRef<MapLibre | null>(null);
  // layer key -> the source it was added with; a layer is rebuilt only when its source changes
  const mounted = useRef(new Map<string, string>());
  const ready = useRef(false);
  const popup = useRef<Popup | null>(null);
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
      // a double click never zooms, in any view: in Search two quick clicks mark a patch positive and then negative
      doubleClickZoom: false,
      attributionControl: { compact: true },
    });
    map.current = m;
    m.once("load", () => {
      ready.current = true;
      latest.current.onMap?.(m);
    });
    m.on("click", (e) => void showLabelIds(m, e.lngLat, latest.current, popup));
    m.on("move", (e) => {
      // only user gestures drive the shared camera; programmatic jumps from other panes carry no originalEvent
      if ((e as { originalEvent?: unknown }).originalEvent === undefined) return;
      const c = m.getCenter();
      latest.current.onCamera({ lat: c.lat, lon: c.lng, zoom: m.getZoom() });
    });
    return () => {
      latest.current.onMap?.(null);
      m.remove();
      map.current = null;
      layersMounted.clear();
      ready.current = false;
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps -- the map is created once; later camera changes go through the effect below

  // follow the shared camera when another pane moved it
  const { camera, layers, projectId, oamUrl } = props;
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

      // new layers land on top, so restack bottom to top in the order asked for
      if (restack) {
        for (const { key } of wanted) m.moveLayer(`lyr:${key}`);
        for (const l of m.getStyle().layers) if (l.id.startsWith("overlay:")) m.moveLayer(l.id);
      }
      for (const { layer, key, opacity } of wanted) {
        m.setLayoutProperty(`lyr:${key}`, "visibility", layer.visible ? "visible" : "none");
        m.setPaintProperty(`lyr:${key}`, "raster-opacity", opacity(layer.opacity));
      }
    };
    // isStyleLoaded() is false whenever tiles are in flight, so it cannot gate changes; only the first load needs waiting for
    if (ready.current) sync();
    else m.once("load", sync);
  }, [layers, projectId, oamUrl]);

  // maplibre-gl.css gives the map element `position: relative`, which would beat an `absolute` class on it, so a wrapper does the sizing
  return (
    <div className="absolute inset-0">
      <div ref={host} className="size-full" />
    </div>
  );
}
