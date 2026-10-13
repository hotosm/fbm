import { droneTiles } from "@/core/drone";
import { type QueueState, type TilePayload } from "@/core/types";

import { api, imageUrl, probabilityUrl } from "./api";

const AHEAD = 2; // tiles loaded ahead of the one being reviewed

const payloads = new Map<number, Promise<TilePayload>>();
let images: HTMLImageElement[] = []; // held until the next preload, so they finish loading into the browser's cache

// the tile at `rank`: the preloaded one when there is one
export function loadTile(rank: number): Promise<TilePayload> {
  const preloaded = payloads.get(rank);
  payloads.delete(rank);
  return preloaded ? preloaded.catch(() => api.tile(rank)) : api.tile(rank);
}

// the tiles that open after `rank`: the next ones not reviewed yet, from the queue's next when `rank` was reviewed before
function ahead(queue: QueueState, rank: number): number[] {
  if (queue.next === null) return [];
  const reviewed = new Set(queue.items.filter((it) => it.status !== null).map((it) => it.rank));
  const out: number[] = [];
  for (let r = reviewed.has(rank) ? queue.next : rank + 1; out.length < AHEAD; r++)
    if (!reviewed.has(r) && r !== rank) out.push(r);
  return out;
}

function urls(tile: TilePayload): string[] {
  const [project, x, y] = tile.key.split("/").map(Number) as [number, number, number];
  return [
    imageUrl(tile.key),
    probabilityUrl(tile.key),
    ...tile.neighbours.map(([dx, dy]) => imageUrl(`${project}/${x + dx}/${y + dy}`)),
    ...droneTiles(tile).map((t) => t.href),
  ];
}

// fetch the next tiles and their images (the dataset's, the probability, the drone imagery) while this one is reviewed
export function preloadAfter(queue: QueueState, rank: number): void {
  const next = ahead(queue, rank);
  for (const r of payloads.keys()) if (!next.includes(r)) payloads.delete(r);
  images = [];
  for (const r of next) {
    let p = payloads.get(r);
    if (!p) {
      p = api.tile(r);
      payloads.set(r, p);
    }
    p.then(
      (tile) => {
        for (const url of urls(tile)) {
          const img = new Image();
          img.src = url;
          images.push(img);
        }
      },
      () => payloads.delete(r), // past the end of the queue, or the server failed: it is fetched again when opened
    );
  }
}
