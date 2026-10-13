import { type Manifest } from "@/core/manifest";

import { type PredictionFileSpec } from "../predictions";

export const PREDICTIONS_REPO = "LundAISociety/hot-building-predictions";
const BASE = `https://huggingface.co/datasets/${PREDICTIONS_REPO}/resolve/main/`;

const url = (path: string): { kind: "url"; url: string } => ({
  kind: "url",
  url: `${BASE}${path.split("/").map(encodeURIComponent).join("/")}`,
});

// the prediction sets of the hub repo, from its manifest.json; the files are read by range requests like the dataset's. Nothing when the hub
// cannot be reached or the manifest is not a format this viewer knows, which leaves the sets of a local folder
export async function discoverHubPredictions(): Promise<PredictionFileSpec[]> {
  try {
    const res = await fetch(`${BASE}manifest.json`);
    if (!res.ok) return [];
    const manifest = (await res.json()) as Omit<Manifest, "format"> & { format: number };
    if (manifest.format !== 1) return [];
    return Object.entries(manifest.predictions).map(([id, p]) => ({
      id,
      label: p.label ?? id,
      channels: p.channels,
      ...(p.channel_names && { channelNames: p.channel_names }),
      source: url(p.file),
      ...(p.polygons && { polygons: url(p.polygons) }),
    }));
  } catch {
    return [];
  }
}
