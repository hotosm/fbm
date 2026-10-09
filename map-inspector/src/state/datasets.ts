import { create } from "zustand";

import { HfDataset, type HfDatasetSpec } from "@/sources/hf/dataset";
import { type DatasetProvider } from "@/sources/types";

const REPO = "LundAISociety/hot-building-segmentation";
const hub = (version: number, label: string): HfDatasetSpec => ({
  id: `v${version}`,
  label,
  base: `https://huggingface.co/datasets/${REPO}/resolve/v${version}/`,
});

// the dataset versions on the hub, numbered 0, 1, 2, ...; a new version is one more entry (a browser cannot list the repo's tags)
export const HUB_DATASETS: readonly HfDatasetSpec[] = [hub(0, "v0 (original HOT dataset)"), hub(1, "v1 (cleaned)")];

interface Registry {
  readonly specs: readonly HfDatasetSpec[];
  // versions found in a local data folder, which are offered next to the hub's
  readonly addLocal: (local: readonly HfDatasetSpec[]) => void;
}

export const useDatasetSpecs = create<Registry>((set) => ({
  specs: HUB_DATASETS,
  addLocal: (local) => {
    set({ specs: [...HUB_DATASETS, ...local] });
  },
}));

export const datasetSpecs = (): readonly HfDatasetSpec[] => useDatasetSpecs.getState().specs;

// one provider per dataset for the whole page, so the explore and compare views share its index and cached tiles
const providers = new Map<string, DatasetProvider>();

export function getDataset(id: string): DatasetProvider | undefined {
  const known = providers.get(id);
  if (known) return known;
  const spec = datasetSpecs().find((d) => d.id === id);
  if (!spec) return undefined;
  const made = new HfDataset(spec);
  providers.set(id, made);
  return made;
}
