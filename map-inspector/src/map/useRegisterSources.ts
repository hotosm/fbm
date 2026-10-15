import { useEffect } from "react";

import { CHANNELS } from "@/core/manifest";
import { OUTSIDE_SOLID_TILE } from "@/core/outside";
import { withCache } from "@/sources/cache";
import { type DatasetProvider, type PredictionInfo, type PredictionProvider, type TileSource } from "@/sources/types";
import { layerKey } from "@/state/layers";

import { registerSource } from "./protocol";

// makes the data providers addressable by layer key from the tile protocol
// the cached sources of each dataset, kept for the page's lifetime and registered under both its own id (`gt@v0`, for layers that name a
// dataset) and the plain `gt` / `imagery` keys when it is the selected one
// the same places as a coverage source, but with the solid tile: the layer's second half, shown only near its slider's maximum
const solidOf = (source: TileSource): TileSource => ({
  ...source,
  id: `${source.id}~solid`,
  getTile: async (key, signal) => ((await source.getTile(key, signal)) ? OUTSIDE_SOLID_TILE : null),
});

const perDataset = new Map<string, { imagery: DatasetProvider["imagery"]; gt: DatasetProvider["groundTruth"] }>();

export function registerDataset(dataset: DatasetProvider): {
  imagery: DatasetProvider["imagery"];
  gt: DatasetProvider["groundTruth"];
} {
  let s = perDataset.get(dataset.id);
  if (!s) {
    s = { imagery: withCache(dataset.imagery, 256), gt: withCache(dataset.groundTruth, 1024) };
    perDataset.set(dataset.id, s);
  }
  registerSource(layerKey({ kind: "imagery", dataset: dataset.id }), s.imagery);
  registerSource(layerKey({ kind: "gt", dataset: dataset.id }), s.gt, { vector: true });
  const coverage = layerKey({ kind: "coverage", dataset: dataset.id });
  registerSource(coverage, dataset.coverage);
  registerSource(`${coverage}~solid`, solidOf(dataset.coverage));
  return s;
}

export function useRegisterSources(
  dataset: DatasetProvider | null,
  predictions: PredictionProvider | null,
  list: readonly PredictionInfo[],
): void {
  useEffect(() => {
    if (!dataset) return;
    const { imagery, gt } = registerDataset(dataset);
    registerSource("imagery", imagery);
    registerSource("gt", gt, { vector: true });
    registerSource("coverage", dataset.coverage);
    registerSource("coverage~solid", solidOf(dataset.coverage));
  }, [dataset]);

  useEffect(() => {
    if (!predictions) return;
    for (const p of list) {
      for (const channel of p.channels) {
        if (CHANNELS.includes(channel))
          registerSource(
            layerKey({ kind: "pred", set: p.id, channel }),
            withCache(predictions.channel(p.id, channel), 256),
            { channel },
          );
      }
      const polygons = predictions.polygons(p.id);
      if (polygons) {
        const cached = withCache(polygons, 1024);
        registerSource(layerKey({ kind: "polygons", set: p.id }), cached, { vector: true });
        registerSource(layerKey({ kind: "corners", set: p.id }), cached, { vector: true, corners: true });
      }
    }
  }, [predictions, list]);
}
