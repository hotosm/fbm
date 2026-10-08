// a decoded tile as plain pixels, independent of where it came from
export interface RgbaTile {
  readonly kind: "rgba";
  readonly size: number;
  readonly data: Uint8ClampedArray; // size * size * 4
}

// one quantised probability channel: values 0..levels-1 on a size x size grid
export interface ChannelTile {
  readonly kind: "channel";
  readonly size: number;
  readonly levels: number;
  readonly data: Uint8Array; // size * size
}

// ground truth as geometry rather than pixels: each building's rings in the pixel coordinates of one z19 tile (0..256, fractional), so
// it can be drawn at any zoom without the blockiness of a raster. `edges` are the parts of the outline that are real: the cuts where
// the data was clipped to the tile's border are left out, so a building that spans several tiles is not scored by their seams
export interface VectorBuilding {
  readonly osmId: number;
  readonly rings: readonly (readonly (readonly [number, number])[])[];
  readonly edges: readonly (readonly (readonly [number, number])[])[];
}

export interface VectorTile {
  readonly kind: "vector";
  readonly x: number; // z19 tile
  readonly y: number;
  readonly buildings: readonly VectorBuilding[];
}

export type Tile = RgbaTile | ChannelTile | VectorTile;
