import { describe, expect, it } from "vitest";

import { parseImageryInput, resolveImagery, tileUrlOf } from "./oamCatalog";

describe("parseImageryInput", () => {
  it("tells templates, GeoTIFFs and OAM ids apart", () => {
    expect(parseImageryInput(" https://tiles.openaerialmap.org/a/0/b/{z}/{x}/{y} ")).toEqual({
      kind: "template",
      url: "https://tiles.openaerialmap.org/a/0/b/{z}/{x}/{y}",
    });
    expect(parseImageryInput("https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/a/0/b.tif")).toEqual({
      kind: "cog",
      url: "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/a/0/b.tif",
    });
    expect(parseImageryInput("6A1CD4FED79856A9CE1CF639")).toEqual({ kind: "id", id: "6a1cd4fed79856a9ce1cf639" });
    expect(parseImageryInput("hello")).toBeNull();
  });

  it("sends OAM tile templates to titiler and keeps the rest", async () => {
    const oam = await resolveImagery("https://tiles.openaerialmap.org/663c/0/663d/{z}/{x}/{y}");
    expect(oam.template).toBe(
      "https://titiler.hotosm.org/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?url=https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/663c/0/663d.tif",
    );
    const cog = await resolveImagery("https://example.org/x/y.tif");
    expect(cog.label).toBe("y.tif");
    expect(tileUrlOf(cog.template, 5, 6)).toBe(
      "https://titiler.hotosm.org/cog/tiles/WebMercatorQuad/19/5/6@1x?url=https://example.org/x/y.tif",
    );
  });
});
