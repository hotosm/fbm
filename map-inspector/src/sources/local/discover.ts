import { startTask } from "@/core/activity";
import { type ChannelName, CHANNELS, type Manifest } from "@/core/manifest";

import { openParquet } from "../parquet";
import { type PredictionFileSpec } from "../predictions";
import { type DataFolder } from "./folder";

const stem = (path: string): string => (path.split("/").pop() ?? path).replace(/\.parquet$/, "");

// prediction files in a folder: those named by its manifest.json (same layout as hot-building-predictions) or, without one, every parquet
// that has a mask/boundary/contact column
export async function discoverPredictions(folder: DataFolder): Promise<PredictionFileSpec[]> {
  const files = await folder.list();
  if (files.includes("manifest.json")) {
    const src = await folder.source("manifest.json");
    const text = src.kind === "url" ? await (await fetch(src.url)).text() : await src.file.text();
    const m = JSON.parse(text) as Manifest;
    return Promise.all(
      Object.entries(m.predictions).map(async ([id, p]) => ({
        id,
        label: id,
        channels: p.channels,
        source: await folder.source(p.file),
      })),
    );
  }
  const parquets = files.filter((f) => f.endsWith(".parquet"));
  const scan = startTask("Reading model files", parquets.length);
  const found = await Promise.all(
    parquets.map(async (path): Promise<PredictionFileSpec | null> => {
      const source = await folder.source(path);
      const { metadata } = await openParquet(source);
      scan.tick();
      const names = new Set(metadata.schema.map((s) => s.name));
      const channels = CHANNELS.filter((c): c is ChannelName => names.has(c));
      return channels.length && names.has("project_id") && names.has("tile_id")
        ? { id: stem(path), label: stem(path), channels, source }
        : null;
    }),
  );
  scan.end();
  return found.filter((f) => f !== null);
}
