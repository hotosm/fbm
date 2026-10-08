import { type HfDatasetSpec } from "@/sources/hf/dataset";

// the dataset versions the viewer offers; a new one is one more entry
export const DATASETS: readonly HfDatasetSpec[] = [
  { id: "v0", label: "v0 (original HOT dataset)", repo: "LundAISociety/hot-building-segmentation", revision: "v0" },
];
