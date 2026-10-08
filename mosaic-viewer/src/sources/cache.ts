import { type Tile } from "@/core/raster";
import { tileKeyId } from "@/core/tile";

import { type TileSource } from "./types";

// remembers the most recent tiles of a source (the promise, so concurrent requests share one fetch); the map and the inspector read the same ones
export function withCache<T extends Tile>(source: TileSource<T>, capacity = 512): TileSource<T> {
  const cache = new Map<string, Promise<T | null>>();
  return {
    ...source,
    getTile(key, signal) {
      const id = tileKeyId(key);
      let p = cache.get(id);
      if (p) {
        cache.delete(id); // re-insert so the map stays in least-recently-used order
      } else {
        p = source.getTile(key, signal);
        p.catch(() => cache.delete(id));
        const oldest = cache.keys().next();
        if (cache.size >= capacity && !oldest.done) cache.delete(oldest.value);
      }
      cache.set(id, p);
      return p;
    },
  };
}
