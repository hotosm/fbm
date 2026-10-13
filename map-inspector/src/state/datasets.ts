import { create } from "zustand";

import { HfDataset, type HfDatasetSpec } from "@/sources/hf/dataset";
import { type DatasetProvider } from "@/sources/types";

const REPO = "LundAISociety/hot-building-segmentation";
const API = `https://huggingface.co/api/datasets/${REPO}/refs`;

interface Refs {
  readonly tags: readonly { readonly name: string }[];
}

// the dataset versions are the repo's tags `v0`, `v1`, `v0.2`, ..., in version order (each dotted number compared in turn)
export function versionTags(refs: Refs): string[] {
  const parts = (tag: string): number[] => tag.slice(1).split(".").map(Number);
  const order = (a: string, b: string): number => {
    const [pa, pb] = [parts(a), parts(b)];
    for (let i = 0; i < Math.max(pa.length, pb.length); i++)
      if ((pa[i] ?? 0) !== (pb[i] ?? 0)) return (pa[i] ?? 0) - (pb[i] ?? 0);
    return 0;
  };
  return refs.tags
    .map((t) => t.name)
    .filter((name) => /^v\d+(\.\d+)*$/.test(name))
    .sort(order);
}

// the versions on the hub, found from its tags; a tag whose manifest cannot be read (not a version of this layout) is left out,
// and so is everything when the hub cannot be reached, which leaves the local versions. The version number is the manifest's
export async function discoverHubDatasets(): Promise<HfDatasetSpec[]> {
  try {
    const res = await fetch(API);
    if (!res.ok) return [];
    const found = await Promise.all(
      versionTags((await res.json()) as Refs).map(async (tag): Promise<HfDatasetSpec | null> => {
        const base = `https://huggingface.co/datasets/${REPO}/resolve/${tag}/`;
        const m = await fetch(`${base}manifest.json`);
        if (!m.ok) return null;
        const manifest = (await m.json()) as { format?: number; dataset?: { label: string; version: number } };
        return manifest.format === 2 && manifest.dataset
          ? { id: tag, label: manifest.dataset.label, base, version: manifest.dataset.version }
          : null;
      }),
    );
    return found.filter((d) => d !== null);
  } catch {
    return [];
  }
}

interface Registry {
  readonly hub: readonly HfDatasetSpec[];
  readonly local: readonly HfDatasetSpec[];
  // what the pickers offer: the local versions, and the hub's that are not also local (the same version number)
  readonly specs: readonly HfDatasetSpec[];
  readonly setSources: (hub: readonly HfDatasetSpec[], local: readonly HfDatasetSpec[]) => void;
}

export const useDatasetSpecs = create<Registry>((set) => ({
  hub: [],
  local: [],
  specs: [],
  setSources: (hub, local) => {
    const localVersions = new Set(local.map((d) => d.version));
    const specs = [...hub.filter((d) => !localVersions.has(d.version)), ...local];
    set({ hub, local, specs });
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
