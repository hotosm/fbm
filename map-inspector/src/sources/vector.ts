import { type Patch } from "@/core/patches";

export interface ResultGroup {
  readonly project: number;
  readonly x: number;
  readonly y: number;
  // patches of the group, best first, as [row, col]
  readonly cells: readonly (readonly [number, number])[];
  readonly best: readonly [number, number];
  // probability of each of the patches above, in the same order
  readonly cell_scores: readonly number[];
  // probability of the best patch under the probe, and its logit
  readonly score: number;
  readonly logit: number;
  readonly mean_logit: number;
  // the building under the best patch (OSM id, 0 for none) and the share of the patch it covers
  readonly osm_id: number;
  readonly label_cover: number;
}

export interface SearchResponse {
  readonly groups: readonly ResultGroup[];
  readonly took_ms: { readonly fit: number; readonly score: number; readonly total: number };
}

export interface Marks {
  readonly positives: readonly Patch[];
  readonly negatives: readonly Patch[];
}

// which patches a search may match: those under a label of the index's dataset, those under none, or all
export type LabelFilter = "labeled" | "unlabeled" | "all";

export interface BackendMeta {
  readonly tiles: number;
  readonly patches: number;
  readonly dataset: string;
}

const LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/;

// the service's base URL without a trailing slash; http and https are the only schemes. Null when there is none to use
export function normaliseBase(raw: string | undefined): string | null {
  const text = raw?.trim();
  if (!text) return null;
  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;
  return url.href.replace(/\/+$/, "");
}

// a page served over https may not call plain http, except localhost, which browsers count as secure: say so instead of failing with
// a bare "Failed to fetch"
export function mixedContentProblem(base: string, pageProtocol: string): string | null {
  const url = new URL(base);
  if (pageProtocol === "https:" && url.protocol === "http:" && !LOCAL.test(url.hostname))
    return `This page is https, so it cannot call the plain-http search service at ${base}. Serve the service over https.`;
  return null;
}

export class SearchError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
  }
}

export class VectorApi {
  constructor(readonly base: string) {}

  private async call<T>(path: string, init: RequestInit = {}, signal?: AbortSignal): Promise<T> {
    const problem = mixedContentProblem(this.base, location.protocol);
    if (problem) throw new SearchError(problem, null);
    const headers: Record<string, string> = { "content-type": "application/json" };
    let res: Response;
    try {
      res = await fetch(`${this.base}${path}`, { ...init, headers, ...(signal && { signal }) });
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") throw e;
      throw new SearchError(`Cannot reach the search service at ${this.base}`, null);
    }
    if (!res.ok) {
      const detail = (await res.json().catch(() => null)) as { detail?: unknown } | null;
      throw new SearchError(
        typeof detail?.detail === "string" ? detail.detail : `The search service answered ${res.status}`,
        res.status,
      );
    }
    return (await res.json()) as T;
  }

  meta(signal?: AbortSignal): Promise<BackendMeta> {
    return this.call("/api/meta", {}, signal);
  }

  search(marks: Marks, k: number, labels: LabelFilter, signal?: AbortSignal): Promise<SearchResponse> {
    const body = {
      positives: marks.positives,
      negatives: marks.negatives,
      k,
      ...(labels !== "all" && { labels }),
    };
    return this.call("/api/search", { method: "POST", body: JSON.stringify(body) }, signal);
  }
}

export function configuredApi(): VectorApi | null {
  const base = normaliseBase(import.meta.env.VITE_VECTOR_SEARCH_URL);
  return base ? new VectorApi(base) : null;
}
