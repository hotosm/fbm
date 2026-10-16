import { type Patch } from "@/core/patches";

// the patches marked as examples for the search, kept in this browser's localStorage: they belong to whoever marked them, and the search
// service stores nothing
const KEY = "mosaic-viewer:search-marks:v1";

export interface SavedMarks {
  readonly positives: readonly Patch[];
  readonly negatives: readonly Patch[];
}

const isPatch = (v: unknown): v is Patch => {
  if (typeof v !== "object" || v === null) return false;
  const p = v as Record<string, unknown>;
  return ["project", "x", "y", "row", "col"].every((k) => Number.isInteger(p[k]));
};

const patches = (v: unknown): Patch[] =>
  Array.isArray(v) ? v.filter(isPatch).map(({ project, x, y, row, col }) => ({ project, x, y, row, col })) : [];

export function loadMarks(): SavedMarks {
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(KEY) ?? "null");
    if (typeof raw !== "object" || raw === null) return { positives: [], negatives: [] };
    const r = raw as Record<string, unknown>;
    return { positives: patches(r.positives), negatives: patches(r.negatives) };
  } catch {
    return { positives: [], negatives: [] }; // unreadable, or storage is blocked: start without marks
  }
}

export function saveMarks(marks: SavedMarks): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(marks));
  } catch {
    // storage is full or blocked: the marks live on until the page is closed
  }
}
