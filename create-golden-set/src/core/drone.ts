import { type TilePayload } from "./types";

const NEIGHBOUR_ZOOM = 20; // the dimmed neighbours need less detail, and 64 tiles each at z22 would be slow

export interface DroneTile {
  readonly key: string;
  readonly href: string;
  readonly x: number; // in the tile's pixels
  readonly y: number;
  readonly size: number;
}

// the titiler tiles of the project's drone imagery over the tile and its neighbours, none when it is no sharper than the tile
export function droneTiles(tile: TilePayload): DroneTile[] {
  const drone = tile.drone;
  if (!drone || drone.zoom <= 19) return [];
  const [, x, y] = tile.key.split("/").map(Number) as [number, number, number];
  const out: DroneTile[] = [];
  for (const [dx, dy] of [[0, 0] as const, ...tile.neighbours]) {
    const zoom = dx === 0 && dy === 0 ? drone.zoom : Math.min(drone.zoom, NEIGHBOUR_ZOOM);
    const f = 2 ** (zoom - 19);
    const step = tile.size / f;
    for (let j = 0; j < f; j++)
      for (let i = 0; i < f; i++) {
        const tx = (x + dx) * f + i;
        const ty = (y + dy) * f + j;
        out.push({
          key: `${zoom}/${tx}/${ty}`,
          href: drone.url.replace("{z}", String(zoom)).replace("{x}", String(tx)).replace("{y}", String(ty)),
          x: dx * tile.size + i * step,
          y: dy * tile.size + j * step,
          size: step,
        });
      }
  }
  return out;
}
