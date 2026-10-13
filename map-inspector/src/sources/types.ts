import { type ChannelName, type ChannelNames } from "@/core/manifest";
import { type Tile, type VectorTile } from "@/core/raster";
import { type TileKey } from "@/core/tile";

// everything the map draws is a TileSource; where the bytes come from (server, HF range requests, a local folder) stays behind it
export interface TileSource<T extends Tile = Tile> {
  readonly id: string;
  readonly label: string;
  // resolves to null when this source has no tile there (outside the project, or no prediction yet), never throws for that
  getTile(key: TileKey, signal?: AbortSignal): Promise<T | null>;
}

export interface ProjectInfo {
  readonly id: number;
  readonly name: string;
  readonly country: string;
  readonly tiles: number;
  // slippy-map template of the project's source imagery on OpenAerialMap
  readonly imageryUrl: string;
}

// the dataset side: imagery and ground truth for one dataset version
export interface DatasetProvider {
  readonly id: string;
  readonly label: string;
  listProjects(): Promise<readonly ProjectInfo[]>;
  // z19 tile coordinates of a project's tiles, for finding where a project is
  tileXY(projectId: number): Promise<readonly (readonly [number, number])[]>;
  imagery: TileSource;
  groundTruth: TileSource;
  // the grey veil: a tile for every place the dataset has no tile of the project, null where it does
  coverage: TileSource;
}

export interface PredictionInfo {
  readonly id: string;
  readonly label: string;
  readonly channels: readonly ChannelName[];
  readonly channelNames?: ChannelNames;
  readonly polygons: boolean;
}

export interface PredictionProvider {
  list(signal?: AbortSignal): Promise<readonly PredictionInfo[]>;
  channel(id: string, channel: ChannelName): TileSource;
  // the buildings the set found as geometry, null when it has none
  polygons(id: string): TileSource<VectorTile> | null;
}
