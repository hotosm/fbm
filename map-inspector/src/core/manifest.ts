// the layout of LundAISociety/hot-building-predictions/manifest.json, which local folders mirror
export const CHANNELS = ["mask", "boundary", "contact"] as const;
export type ChannelName = (typeof CHANNELS)[number];
// what a prediction set can show: its channels, and its polygons when it has them
export const OVERLAYS = [...CHANNELS, "polygons"] as const;
export type Overlay = (typeof OVERLAYS)[number];

export interface DatasetEntry {
  readonly repo: string;
  readonly revision: string;
  readonly label: string;
  readonly tiles: number;
}

export interface ModelEntry {
  readonly repo: string;
  readonly revision: string;
  readonly trained_on: string;
}

// what a channel of a set is called on screen: the set may keep something else in a slot (a depth map in `contact`), and says so here
export type ChannelNames = Readonly<Partial<Record<ChannelName, string>>>;
const capitalise = (s: string): string => `${s[0]?.toUpperCase() ?? ""}${s.slice(1)}`;
export const channelName = (names: ChannelNames | undefined, channel: ChannelName): string =>
  capitalise(names?.[channel] ?? channel);

export interface PredictionEntry {
  // the name to show, when the id is only a slug
  readonly label?: string;
  // what its channels are called, for the ones that are not what their slot is named (`{"contact": "depth"}`)
  readonly channel_names?: ChannelNames;
  readonly model: string;
  readonly dataset: string;
  readonly channels: readonly ChannelName[];
  readonly file: string;
  // the buildings the model found as polygons, when it has them (same tiles, same order)
  readonly polygons?: string;
}

export interface Manifest {
  readonly format: 1;
  readonly datasets: Readonly<Record<string, DatasetEntry>>;
  readonly models: Readonly<Record<string, ModelEntry>>;
  readonly predictions: Readonly<Record<string, PredictionEntry>>;
}
