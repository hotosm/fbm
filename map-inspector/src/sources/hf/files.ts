// huggingface.co/api/.../tree only allows huggingface.co as its CORS origin, so a static site cannot list a repo's files. The manifest may
// name them (`files`); for published versions without that, this table is the fallback, generated from the tree API.
export const KNOWN_FILES: Readonly<Record<string, readonly string[]>> = {
  "LundAISociety/hot-building-segmentation@v0": [
    ...Array.from({ length: 11 }, (_, i) => `data/train-${String(i).padStart(5, "0")}-of-00011.parquet`),
    ...Array.from({ length: 2 }, (_, i) => `data/validation-${String(i).padStart(5, "0")}-of-00002.parquet`),
    ...Array.from({ length: 2 }, (_, i) => `data/test-${String(i).padStart(5, "0")}-of-00002.parquet`),
  ],
};

export const hfResolveUrl = (repo: string, revision: string, path: string): string =>
  `https://huggingface.co/datasets/${repo}/resolve/${revision}/${path}`;
