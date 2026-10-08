import { useEffect } from "react";

import { CHANNELS } from "@/core/manifest";
import { withCache } from "@/sources/cache";
import { type DatasetProvider, type PredictionInfo, type PredictionProvider } from "@/sources/types";
import { layerKey } from "@/state/layers";

import { registerSource } from "./protocol";

// makes the data providers addressable by layer key from the tile protocol; the same cached sources serve the inspector
export const cachedGt = new WeakMap<DatasetProvider, DatasetProvider["groundTruth"]>();

export function useRegisterSources(
  dataset: DatasetProvider | null,
  predictions: PredictionProvider | null,
  list: readonly PredictionInfo[],
): void {
  useEffect(() => {
    if (!dataset) return;
    registerSource("imagery", withCache(dataset.imagery, 256));
    const gt = withCache(dataset.groundTruth, 256);
    cachedGt.set(dataset, gt);
    registerSource("gt", gt);
  }, [dataset]);

  useEffect(() => {
    if (!predictions) return;
    for (const p of list) {
      for (const channel of p.channels) {
        if (CHANNELS.includes(channel))
          registerSource(
            layerKey({ kind: "pred", set: p.id, channel }),
            withCache(predictions.channel(p.id, channel), 256),
            channel,
          );
      }
    }
  }, [predictions, list]);
}
