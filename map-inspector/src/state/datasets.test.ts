import { describe, expect, it } from "vitest";

import { versionTags } from "./datasets";

describe("versionTags", () => {
  it("takes the v<number>[.<number>...] tags in version order and ignores other refs", () => {
    const tags = ["v10", "v0.2", "v2", "v0", "v1.0-hotosm", "latest", "v1", "v0.10"].map((name) => ({ name }));
    expect(versionTags({ tags })).toEqual(["v0", "v0.2", "v0.10", "v1", "v2", "v10"]);
  });

  it("has none for a repo without version tags", () => {
    expect(versionTags({ tags: [] })).toEqual([]);
  });
});
