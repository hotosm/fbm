// which buildings of a vector tile lie under a point, in the tile's pixel coordinates (0..256, fractional)
import { type VectorTile } from "./raster";

type Rings = VectorTile["buildings"][number]["rings"];

// even-odd over all the rings of one building, so a ring inside another is a hole, as the map draws it
export function ringsContain(rings: Rings, px: number, py: number): boolean {
  let inside = false;
  for (const ring of rings) {
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i] ?? [0, 0];
      const [xj, yj] = ring[j] ?? [0, 0];
      if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
    }
  }
  return inside;
}

export const idsAt = (tile: VectorTile, px: number, py: number): number[] =>
  tile.buildings.filter((b) => ringsContain(b.rings, px, py)).map((b) => b.osmId);
