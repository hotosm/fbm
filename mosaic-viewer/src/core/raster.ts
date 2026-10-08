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

// ground truth as one building index per pixel (0 = background); `buildings[i - 1]` says which OSM feature index i is
export interface BuildingRef {
  readonly osmType: string;
  readonly osmId: number;
}

export interface LabelTile {
  readonly kind: "label";
  readonly size: number;
  readonly data: Uint16Array; // size * size
  readonly buildings: readonly BuildingRef[];
}

export type Tile = RgbaTile | ChannelTile | LabelTile;
