import { describe, expect, it } from "vitest";

import { oamTileUrl } from "./oam";

describe("oamTileUrl", () => {
  it("points at the titiler tile the OAM redirect names", () => {
    expect(
      oamTileUrl("https://tiles.openaerialmap.org/663c76196049ef00013b8494/0/663c76196049ef00013b8495/{z}/{x}/{y}"),
    ).toBe(
      "https://titiler.hotosm.org/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@1x?url=https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/663c76196049ef00013b8494/0/663c76196049ef00013b8495.tif",
    );
  });
  it("leaves any other imagery url alone", () => {
    expect(oamTileUrl("https://example.org/{z}/{x}/{y}.png")).toBe("https://example.org/{z}/{x}/{y}.png");
  });
});
