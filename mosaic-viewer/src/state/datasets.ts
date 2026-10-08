import { HfDataset, type HfDatasetSpec } from "@/sources/hf/dataset";
import { type DatasetProvider } from "@/sources/types";

// the dataset versions the viewer offers; a new one is one more entry
export const DATASETS: readonly HfDatasetSpec[] = [
  { id: "v0", label: "v0 (original HOT dataset)", repo: "LundAISociety/hot-building-segmentation", revision: "v0" },
];

// one provider per dataset for the whole page, so the explore and compare views share its index and cached tiles
const providers = new Map<string, DatasetProvider>();

export function getDataset(id: string): DatasetProvider | undefined {
  const known = providers.get(id);
  if (known) return known;
  const spec = DATASETS.find((d) => d.id === id);
  if (!spec) return undefined;
  const made = new HfDataset(spec);
  providers.set(id, made);
  return made;
}
