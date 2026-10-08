// slippy-map tile addressing at the dataset's fixed zoom; every dataset tile is a 256 px z19 tile
export const ZOOM = 19;
export const TILE_PX = 256;
// the coarsest zoom dataset layers are drawn at, by compositing the z19 tiles under each coarser tile (4^(19 - z) of them), so
// lowering it costs quadratically more requests per tile; below it the dataset is not drawn
export const MIN_ZOOM = 16;
// the finest zoom ground truth is drawn at, as geometry; other layers are z19 rasters and are enlarged beyond that
export const MAX_VECTOR_ZOOM = 22;

export interface TileKey {
  readonly projectId: number;
  readonly x: number;
  readonly y: number;
}

export const tileKeyId = (k: TileKey): string => `${k.projectId}/${k.x}/${k.y}`;

export const lon = (x: number): number => (x / 2 ** ZOOM) * 360 - 180;
export const lat = (y: number): number => (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / 2 ** ZOOM))) * 180) / Math.PI;

// fractional tile coordinates of a position, so the pixel inside a tile is (frac * TILE_PX)
export const toTile = (latDeg: number, lonDeg: number): { x: number; y: number } => ({
  x: ((lonDeg + 180) / 360) * 2 ** ZOOM,
  y: ((1 - Math.asinh(Math.tan((latDeg * Math.PI) / 180)) / Math.PI) / 2) * 2 ** ZOOM,
});
