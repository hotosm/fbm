import { describe, expect, it } from "vitest";

import { versionTags } from "./datasets";

describe("versionTags", () => {
  it("takes the v<number> tags in numeric order and ignores other refs", () => {
    const tags = ["v10", "v2", "v0", "v1.0-hotosm", "latest", "v1"].map((name) => ({ name }));
    expect(versionTags({ tags })).toEqual([0, 1, 2, 10]);
  });

  it("has none for a repo without version tags", () => {
    expect(versionTags({ tags: [] })).toEqual([]);
  });
});
