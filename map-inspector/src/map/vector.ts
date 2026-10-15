import { type VectorTile } from "@/core/raster";
import { TILE_PX, ZOOM } from "@/core/tile";

import { buildingRgb } from "./colors";

const rgb = ([r, g, b]: readonly number[]): string => `rgb(${r ?? 0},${g ?? 0},${b ?? 0})`;
const OUTLINE = 0.55; // outlines are a darker shade of the fill, so they read at any opacity

type Context = OffscreenCanvasRenderingContext2D;

// buildings of z19 tiles drawn into the 256 px canvas of tile (z, x, y), for any z. A tile of a finer zoom shows a part of one z19 tile
// at several times its size, and a coarser one shows many of them smaller, so the edges are as sharp as the screen allows at every
// zoom, unlike a raster tile enlarged past its own resolution
export function drawBuildings(ctx: Context, tiles: readonly VectorTile[], z: number, x: number, y: number): void {
  const scale = 2 ** (z - ZOOM);
  const path = (t: VectorTile, lines: readonly (readonly (readonly [number, number])[])[], closed: boolean): Path2D => {
    const p = new Path2D();
    const ox = t.x * TILE_PX * scale - x * TILE_PX;
    const oy = t.y * TILE_PX * scale - y * TILE_PX;
    for (const line of lines) {
      line.forEach(([px, py], i) => {
        if (i === 0) p.moveTo(px * scale + ox, py * scale + oy);
        else p.lineTo(px * scale + ox, py * scale + oy);
      });
      if (closed) p.closePath();
    }
    return p;
  };

  // every fill first, so a building's outline is never painted over by a neighbour's fill
  ctx.lineJoin = "round";
  for (const t of tiles) {
    for (const b of t.buildings) {
      const colour = rgb(buildingRgb(b.osmId));
      const shape = path(t, b.rings, true);
      ctx.fillStyle = colour;
      ctx.fill(shape, "evenodd");
      // a building cut by a tile border is two pieces that meet exactly; antialiasing leaves a hairline between them unless they overlap
      ctx.strokeStyle = colour;
      ctx.lineWidth = 0.75;
      ctx.stroke(shape);
    }
  }
  ctx.lineWidth = 1;
  for (const t of tiles) {
    for (const b of t.buildings) {
      ctx.strokeStyle = rgb(buildingRgb(b.osmId).map((c) => Math.round(c * OUTLINE)));
      ctx.stroke(path(t, b.edges, false));
    }
  }
}

// the corners layer: below this zoom a z19 tile is a quarter of its size or less and its dots would cover the buildings
export const CORNERS_MIN_ZOOM = 18;
const CORNER_RADIUS = 2.5; // canvas px, the same on screen at every zoom

// a dot on every vertex of the buildings' outlines, white ringed in black so it shows on any imagery. Only the vertices of the real
// outline (`edges`) are marked, not the ones the tile border cut in
export function drawCorners(ctx: Context, tiles: readonly VectorTile[], z: number, x: number, y: number): void {
  const scale = 2 ** (z - ZOOM);
  const dots = new Path2D();
  for (const t of tiles) {
    const ox = t.x * TILE_PX * scale - x * TILE_PX;
    const oy = t.y * TILE_PX * scale - y * TILE_PX;
    for (const b of t.buildings) {
      for (const line of b.edges) {
        for (const [px, py] of line) {
          const cx = px * scale + ox;
          const cy = py * scale + oy;
          dots.moveTo(cx + CORNER_RADIUS, cy);
          dots.arc(cx, cy, CORNER_RADIUS, 0, 2 * Math.PI);
        }
      }
    }
  }
  ctx.fillStyle = "#ffffff";
  ctx.fill(dots);
  ctx.strokeStyle = "#000000";
  ctx.lineWidth = 1;
  ctx.stroke(dots);
}
