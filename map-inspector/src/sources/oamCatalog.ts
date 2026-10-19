import { cogTileUrl, oamTileUrl } from "./oam";

// OpenAerialMap's catalogue, for running a model on imagery outside the dataset's projects. The classic api.openaerialmap.org/meta only
// allows map.openaerialmap.org as an origin; HOT's STAC API serves the same images to any origin
const STAC = "https://api.imagery.hotosm.org/stac/collections/openaerialmap/items";

export interface Imagery {
  // what the inference cache is keyed by: the same tile of other imagery is another input
  readonly id: string;
  readonly label: string;
  // slippy-map template of 256 px tiles; z19 tiles of it are the model's input
  readonly template: string;
}

export interface CatalogImage extends Imagery {
  readonly date: string;
  readonly gsd: number | null;
  readonly platform: string;
}

export type ImageryInput =
  | { readonly kind: "template"; readonly url: string }
  | { readonly kind: "cog"; readonly url: string }
  | { readonly kind: "id"; readonly id: string };

// what someone pasted: a tile template (OAM's own, titiler's, any {z}/{x}/{y}), a GeoTIFF URL, or an OAM image id
export function parseImageryInput(text: string): ImageryInput | null {
  const t = text.trim();
  if (/^https?:\/\//.test(t) && t.includes("{z}") && t.includes("{x}") && t.includes("{y}"))
    return { kind: "template", url: t };
  if (/^https?:\/\/\S+\.tiff?$/i.test(t)) return { kind: "cog", url: t };
  if (/^[0-9a-f]{24}$/i.test(t)) return { kind: "id", id: t.toLowerCase() };
  return null;
}

interface StacItem {
  readonly id: string;
  readonly assets?: { readonly visual?: { readonly href?: string } };
  readonly properties?: {
    readonly title?: string;
    readonly gsd?: number;
    readonly start_datetime?: string;
    readonly datetime?: string | null;
    readonly "oam:platform_type"?: string;
  };
}

function fromItem(item: StacItem): CatalogImage | null {
  const tif = item.assets?.visual?.href;
  if (!tif) return null;
  const p = item.properties ?? {};
  return {
    id: `oam:${item.id}`,
    label: p.title ?? item.id,
    template: cogTileUrl(tif),
    date: (p.start_datetime ?? p.datetime ?? "").slice(0, 10),
    gsd: p.gsd ?? null,
    platform: p["oam:platform_type"] ?? "",
  };
}

// the OAM images over a box (lon/lat), finest first
export async function searchImagery(
  bbox: readonly [number, number, number, number],
  signal?: AbortSignal,
): Promise<CatalogImage[]> {
  const r = await fetch(`${STAC}?bbox=${bbox.map((v) => v.toFixed(6)).join(",")}&limit=50`, signal ? { signal } : {});
  if (!r.ok) throw new Error(`OAM catalogue: HTTP ${r.status}`);
  const fc = (await r.json()) as { features?: StacItem[] };
  return (fc.features ?? [])
    .map(fromItem)
    .filter((i): i is CatalogImage => i !== null)
    .sort((a, b) => (a.gsd ?? Infinity) - (b.gsd ?? Infinity));
}

export async function resolveImagery(text: string, signal?: AbortSignal): Promise<Imagery> {
  const input = parseImageryInput(text);
  if (!input) throw new Error("Paste a tile URL with {z}/{x}/{y}, a GeoTIFF URL or a 24-character OAM image id");
  switch (input.kind) {
    case "template": {
      const template = oamTileUrl(input.url);
      return { id: `url:${template}`, label: shortName(input.url), template };
    }
    case "cog":
      return { id: `cog:${input.url}`, label: shortName(input.url), template: cogTileUrl(input.url) };
    case "id": {
      const r = await fetch(`${STAC}/${input.id}`, signal ? { signal } : {});
      if (!r.ok) throw new Error(`OAM image ${input.id}: HTTP ${r.status}`);
      const img = fromItem((await r.json()) as StacItem);
      if (!img) throw new Error(`OAM image ${input.id} has no GeoTIFF`);
      return img;
    }
  }
}

const shortName = (url: string): string => {
  const parts = url.split("?")[0]?.split("/").filter(Boolean) ?? [];
  return parts.filter((p) => !p.startsWith("{")).at(-1) ?? url;
};

// the z19 tile URL of a template
export const tileUrlOf = (template: string, x: number, y: number, z = 19): string =>
  template.replace("{z}", String(z)).replace("{x}", String(x)).replace("{y}", String(y));
