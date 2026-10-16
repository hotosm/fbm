import type { Feature, FeatureCollection, LineString, Polygon } from "geojson";

import { lat, lon, TILE_PX, toTile } from "./tile";

// the vector index splits every z19 tile into GRID x GRID patches of PATCH_PX tile pixels (the tile is scaled to 512 px for the encoder,
// 16 px patches there). Row 0 is the north edge, column 0 the west edge
export const GRID = 32;
export const PATCH_PX = TILE_PX / GRID;

export interface Patch {
  readonly project: number;
  readonly x: number;
  readonly y: number;
  readonly row: number;
  readonly col: number;
}

export const patchKey = (p: Patch): string => `${p.project}/${p.x}/${p.y}/${p.row}/${p.col}`;
export const samePatch = (a: Patch, b: Patch): boolean => patchKey(a) === patchKey(b);

// the patch's corners, west to east and north to south, as a closed lon/lat ring
export function patchRing(p: Patch): [number, number][] {
  const x0 = p.x + p.col / GRID;
  const x1 = p.x + (p.col + 1) / GRID;
  const y0 = p.y + p.row / GRID;
  const y1 = p.y + (p.row + 1) / GRID;
  return [
    [lon(x0), lat(y0)],
    [lon(x1), lat(y0)],
    [lon(x1), lat(y1)],
    [lon(x0), lat(y1)],
    [lon(x0), lat(y0)],
  ];
}

export const patchCentre = (p: Patch): { lat: number; lon: number } => ({
  lat: lat(p.y + (p.row + 0.5) / GRID),
  lon: lon(p.x + (p.col + 0.5) / GRID),
});

// the patch under a position, in the tile of `project`
export function patchAt(project: number, latDeg: number, lonDeg: number): Patch {
  const t = toTile(latDeg, lonDeg);
  const x = Math.floor(t.x);
  const y = Math.floor(t.y);
  return {
    project,
    x,
    y,
    row: Math.min(GRID - 1, Math.floor((t.y - y) * GRID)),
    col: Math.min(GRID - 1, Math.floor((t.x - x) * GRID)),
  };
}

export interface Bounds {
  readonly west: number;
  readonly south: number;
  readonly east: number;
  readonly north: number;
}

// patch boundaries within `b`: the lines are straight in lon/lat, so each one runs across the whole view. Tile borders (every GRID-th
// line) are flagged so they can be drawn stronger. Returns null when there would be more than `limit` lines, i.e. zoomed out too far
export function gridLines(b: Bounds, limit = 600): FeatureCollection<LineString, { tile: boolean }> | null {
  const nw = toTile(b.north, b.west);
  const se = toTile(b.south, b.east);
  const i0 = Math.floor(nw.x * GRID);
  const i1 = Math.ceil(se.x * GRID);
  const j0 = Math.floor(nw.y * GRID);
  const j1 = Math.ceil(se.y * GRID);
  if (i1 - i0 + (j1 - j0) > limit) return null;
  const features: Feature<LineString, { tile: boolean }>[] = [];
  const west = lon(i0 / GRID);
  const east = lon(i1 / GRID);
  const north = lat(j0 / GRID);
  const south = lat(j1 / GRID);
  for (let i = i0; i <= i1; i++) {
    const x = lon(i / GRID);
    features.push({
      type: "Feature",
      properties: { tile: i % GRID === 0 },
      geometry: {
        type: "LineString",
        coordinates: [
          [x, north],
          [x, south],
        ],
      },
    });
  }
  for (let j = j0; j <= j1; j++) {
    const y = lat(j / GRID);
    features.push({
      type: "Feature",
      properties: { tile: j % GRID === 0 },
      geometry: {
        type: "LineString",
        coordinates: [
          [west, y],
          [east, y],
        ],
      },
    });
  }
  return { type: "FeatureCollection", features };
}

export interface ScoredPatch {
  readonly patch: Patch;
  readonly score: number; // how well it matched, 0..1
}

// the outlines of matched patches, each carrying its score for the map to colour by
export function scoredPolygons(items: readonly ScoredPatch[]): FeatureCollection<Polygon, { score: number }> {
  return {
    type: "FeatureCollection",
    features: items.map(({ patch, score }) => ({
      type: "Feature",
      properties: { score },
      geometry: { type: "Polygon", coordinates: [patchRing(patch)] },
    })),
  };
}

export type MarkKind = "positive" | "negative" | "focus";

export interface Mark {
  readonly patch: Patch;
  readonly kind: MarkKind;
}

export function patchPolygons(patches: readonly Mark[]): FeatureCollection<Polygon, { kind: MarkKind }> {
  return {
    type: "FeatureCollection",
    features: patches.map(({ patch, kind }) => ({
      type: "Feature",
      properties: { kind },
      geometry: { type: "Polygon", coordinates: [patchRing(patch)] },
    })),
  };
}
