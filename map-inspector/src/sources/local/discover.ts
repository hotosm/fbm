import { startTask } from "@/core/activity";
import { type ChannelName, CHANNELS, type Manifest } from "@/core/manifest";

import { type HfDatasetSpec } from "../hf/dataset";
import { openParquet } from "../parquet";
import { type PredictionFileSpec } from "../predictions";
import { type DataFolder } from "./folder";

const stem = (path: string): string => (path.split("/").pop() ?? path).replace(/\.parquet$/, "");

// the folders of a data folder that hold a dataset version: <name>/manifest.json
const datasetDirs = (files: readonly string[]): string[] =>
  files.filter((f) => /^[^/]+\/manifest\.json$/.test(f)).map((f) => f.slice(0, f.indexOf("/")));

// dataset versions in a data folder, each served at its own URL like a hub revision. Only a folder the page can fetch from
// (the dev or preview server's mount) qualifies; a folder picked in the browser has no URL to read the tile files from
export async function discoverDatasets(folder: DataFolder): Promise<HfDatasetSpec[]> {
  const found = await Promise.all(
    datasetDirs(await folder.list()).map(async (dir): Promise<HfDatasetSpec | null> => {
      const src = await folder.source(`${dir}/manifest.json`);
      if (src.kind !== "url") return null;
      const m = (await (await fetch(src.url)).json()) as {
        format?: number;
        dataset?: { label: string; version: number };
      };
      return m.format === 2 && m.dataset
        ? {
            id: `local:${dir}`,
            label: `${m.dataset.label} (local)`,
            base: src.url.slice(0, -"manifest.json".length),
            version: m.dataset.version,
          }
        : null;
    }),
  );
  return found.filter((d) => d !== null);
}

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
        label: p.label ?? id,
        channels: p.channels,
        ...(p.channel_names && { channelNames: p.channel_names }),
        source: await folder.source(p.file),
        ...(p.polygons && files.includes(p.polygons) && { polygons: await folder.source(p.polygons) }),
      })),
    );
  }
  // a dataset version's tile files are parquet too, and are not predictions
  const taken = datasetDirs(files).map((d) => `${d}/`);
  const parquets = files.filter((f) => f.endsWith(".parquet") && !taken.some((d) => f.startsWith(d)));
  const scan = startTask("Reading model files", parquets.length);
  const found = await Promise.all(
    parquets.map(async (path): Promise<PredictionFileSpec | null> => {
      const source = await folder.source(path);
      const { metadata } = await openParquet(source);
      scan.tick();
      const names = new Set(metadata.schema.map((s) => s.name));
      const channels = CHANNELS.filter((c): c is ChannelName => names.has(c));
      // without a manifest, a polygons file next to a channels file belongs to it
      const beside = path.replace(/[^/]+$/, "polygons.parquet");
      return channels.length && names.has("project_id") && names.has("tile_id")
        ? {
            id: stem(path),
            label: stem(path),
            channels,
            source,
            ...(path !== beside && files.includes(beside) && { polygons: await folder.source(beside) }),
          }
        : null;
    }),
  );
  scan.end();
  return found.filter((f) => f !== null);
}
