import { afterEach, describe, expect, it, vi } from "vitest";

import { mixedContentProblem, normaliseBase, VectorApi } from "./vector";

describe("normaliseBase", () => {
  it("accepts http and https and drops trailing slashes", () => {
    expect(normaliseBase("https://search.example.org/")).toBe("https://search.example.org");
    expect(normaliseBase(" http://localhost:8765//")).toBe("http://localhost:8765");
    expect(normaliseBase("https://example.org/prefix/")).toBe("https://example.org/prefix");
  });
  it("refuses everything else", () => {
    expect(normaliseBase(undefined)).toBeNull();
    expect(normaliseBase("")).toBeNull();
    expect(normaliseBase("not a url")).toBeNull();
    expect(normaliseBase("ftp://example.org")).toBeNull();
  });
});

describe("mixedContentProblem", () => {
  it("objects to plain http from an https page, except for localhost", () => {
    expect(mixedContentProblem("http://search.example.org", "https:")).toMatch(/https/);
    expect(mixedContentProblem("http://localhost:8765", "https:")).toBeNull();
    expect(mixedContentProblem("http://127.0.0.1:8765", "https:")).toBeNull();
    expect(mixedContentProblem("http://search.example.org", "http:")).toBeNull();
    expect(mixedContentProblem("https://search.example.org", "https:")).toBeNull();
  });
});

describe("VectorApi", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("posts the marks and returns the groups", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify({ groups: [], took_ms: { fit: 1, score: 2, total: 3 } })));
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("location", { protocol: "http:" });
    const api = new VectorApi("http://localhost:8765");
    const patch = { project: 1, x: 2, y: 3, row: 4, col: 5 };
    const out = await api.search({ positives: [patch], negatives: [] }, 40, "labeled");
    expect(out.took_ms.total).toBe(3);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://localhost:8765/api/search");
    expect((init.headers as Record<string, string>)["content-type"]).toBe("application/json");
    expect(JSON.parse(init.body as string)).toEqual({
      positives: [patch],
      negatives: [],
      k: 40,
      labels: "labeled",
    });
  });

  it("turns the service's detail into the error message", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(new Response(JSON.stringify({ detail: "tile 1/2/3 is not in the index" }), { status: 404 })),
    );
    vi.stubGlobal("location", { protocol: "http:" });
    await expect(new VectorApi("http://localhost:8765").meta()).rejects.toThrow("tile 1/2/3 is not in the index");
  });

  it("explains a service that cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    vi.stubGlobal("location", { protocol: "http:" });
    await expect(new VectorApi("http://localhost:8765").meta()).rejects.toThrow(/Cannot reach/);
  });
});
