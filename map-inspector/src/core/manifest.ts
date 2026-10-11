// the layout of LundAISociety/hot-building-predictions/manifest.json, which local folders mirror
export const CHANNELS = ["mask", "boundary", "contact"] as const;
export type ChannelName = (typeof CHANNELS)[number];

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

export interface PredictionEntry {
  // the name to show, when the id is only a slug
  readonly label?: string;
  readonly model: string;
  readonly dataset: string;
  readonly channels: readonly ChannelName[];
  readonly file: string;
}

export interface Manifest {
  readonly format: 1;
  readonly datasets: Readonly<Record<string, DatasetEntry>>;
  readonly models: Readonly<Record<string, ModelEntry>>;
  readonly predictions: Readonly<Record<string, PredictionEntry>>;
}
