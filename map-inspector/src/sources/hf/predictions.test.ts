import { afterEach, describe, expect, it, vi } from "vitest";

import { discoverHubPredictions } from "./predictions";

const respond = (body: unknown, ok = true): void => {
  vi.stubGlobal("fetch", () => Promise.resolve({ ok, json: () => Promise.resolve(body) }));
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("discoverHubPredictions", () => {
  it("lists the sets of the hub manifest with the URLs of their files", async () => {
    respond({
      format: 1,
      predictions: {
        "hot-dino-buildings": {
          label: "HOT DINO Buildings",
          model: "m",
          dataset: "v0",
          channels: ["mask", "boundary"],
          file: "predictions/hot-dino-buildings/channels.parquet",
          polygons: "predictions/hot-dino-buildings/polygons.parquet",
        },
        plain: { model: "m", dataset: "v0", channels: ["mask"], file: "predictions/plain/channels.parquet" },
      },
    });
    const [dino, plain] = await discoverHubPredictions();
    expect(dino?.label).toBe("HOT DINO Buildings");
    expect(dino?.source).toEqual({
      kind: "url",
      url: "https://huggingface.co/datasets/LundAISociety/hot-building-predictions/resolve/main/predictions/hot-dino-buildings/channels.parquet",
    });
    expect(dino?.polygons).toBeDefined();
    expect(plain?.label).toBe("plain");
    expect(plain?.polygons).toBeUndefined();
  });

  it("finds nothing when the hub cannot be reached or the format is unknown", async () => {
    respond({}, false);
    expect(await discoverHubPredictions()).toEqual([]);
    respond({ format: 2, predictions: {} });
    expect(await discoverHubPredictions()).toEqual([]);
    vi.stubGlobal("fetch", () => Promise.reject(new Error("offline")));
    expect(await discoverHubPredictions()).toEqual([]);
  });
});
