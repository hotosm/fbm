import { droneTiles } from "@/core/drone";
import { type TilePayload } from "@/core/types";

import { asset, probability, readTile } from "./hub";

const payloads = new Map<number, Promise<TilePayload>>();
let images: HTMLImageElement[] = []; // held until the next preload, so they finish loading into the browser's cache

// the tile at `rank`: the preloaded one when there is one
export function loadTile(rank: number): Promise<TilePayload> {
  const preloaded = payloads.get(rank);
  payloads.delete(rank);
  return preloaded ? preloaded.catch(() => readTile(rank)) : readTile(rank);
}

// fetch the tiles at `ranks` and their images (the repo's, the probability, the drone imagery) while this one is reviewed
export function preload(ranks: readonly number[]): void {
  for (const r of payloads.keys()) if (!ranks.includes(r)) payloads.delete(r);
  images = [];
  for (const r of ranks) {
    let p = payloads.get(r);
    if (!p) {
      p = readTile(r);
      payloads.set(r, p);
    }
    p.then(
      (tile) => {
        for (const path of Object.values(tile.images)) void asset(path);
        void probability(tile.probability);
        for (const t of droneTiles(tile)) {
          const img = new Image();
          img.src = t.href;
          images.push(img);
        }
      },
      () => payloads.delete(r), // fetched again when opened
    );
  }
}
