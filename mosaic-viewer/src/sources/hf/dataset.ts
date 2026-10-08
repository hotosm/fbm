import { withTask } from "@/core/activity";
import { realEdges } from "@/core/geometry";
import { OUTSIDE_TILE } from "@/core/outside";
import { type RgbaTile, type VectorTile } from "@/core/raster";
import { type Ring } from "@/core/rasterize";
import { TILE_PX, type TileKey, tileKeyId, toTile } from "@/core/tile";

import { decodeImagery } from "../imagery";
import { openParquet, type ParquetFile, readRows } from "../parquet";
import { type DatasetProvider, type ProjectInfo, type TileSource } from "../types";
import { hfResolveUrl, KNOWN_FILES } from "./files";

export interface HfDatasetSpec {
  readonly id: string;
  readonly label: string;
  readonly repo: string;
  readonly revision: string;
  readonly files?: readonly string[];
}

interface TileLocation {
  readonly file: ParquetFile;
  readonly row: number;
}

interface DatasetIndex {
  readonly tiles: Map<string, TileLocation>;
  readonly projects: ProjectInfo[];
  readonly tileXY: Map<number, [number, number][]>;
}

const str = (v: unknown): string => (typeof v === "string" ? v : "");
const num = (v: unknown): number => Number(v);

// one pass over the cheap columns of every file (about 5 KB each) tells where every (project, x, y) tile lives
async function buildIndex(files: readonly ParquetFile[], onFile: () => void): Promise<DatasetIndex> {
  const tiles = new Map<string, TileLocation>();
  const tileXY = new Map<number, [number, number][]>();
  const meta = new Map<number, { name: string; country: string; imageryUrl: string }>();
  await Promise.all(
    files.map(async (file) => {
      const rows = await readRows(
        file,
        ["project_id", "tile_x", "tile_y", "project_name", "country", "imagery_url"],
        0,
        file.numRows,
      );
      onFile();
      rows.forEach((r, row) => {
        const projectId = num(r.project_id);
        const x = num(r.tile_x);
        const y = num(r.tile_y);
        tiles.set(tileKeyId({ projectId, x, y }), { file, row });
        let xy = tileXY.get(projectId);
        if (!xy) tileXY.set(projectId, (xy = []));
        xy.push([x, y]);
        if (!meta.has(projectId))
          meta.set(projectId, {
            name: str(r.project_name).trim(),
            country: str(r.country),
            imageryUrl: str(r.imagery_url),
          });
      });
    }),
  );
  const projects = [...tileXY].map(([id, xy]) => ({
    id,
    tiles: xy.length,
    name: meta.get(id)?.name ?? "",
    country: meta.get(id)?.country ?? "",
    imageryUrl: meta.get(id)?.imageryUrl ?? "",
  }));
  projects.sort((a, b) => b.tiles - a.tiles);
  return { tiles, projects, tileXY };
}

interface GeoFeature {
  readonly geometry: { readonly type: string; readonly coordinates: unknown } | null;
  readonly properties: { readonly osm_type?: string; readonly osm_id?: number };
}

// GeoJSON lon/lat rings -> pixel rings of tile (x, y); the polygons rasterised this way reproduce the dataset mask exactly
function toPixelRings(coords: readonly (readonly (readonly [number, number])[])[], x: number, y: number): Ring[] {
  return coords.map((ring) =>
    ring.map(([lonDeg, latDeg]) => {
      const t = toTile(latDeg, lonDeg);
      return [(t.x - x) * TILE_PX, (t.y - y) * TILE_PX] as const;
    }),
  );
}

interface ParsedBuilding {
  readonly osmId: number;
  readonly rings: Ring[]; // every ring of every polygon of the feature, holes included
}

// one tile's label_geojson as buildings with rings in the tile's pixel coordinates
function parseBuildings(geojson: string, x: number, y: number): ParsedBuilding[] {
  const features = (JSON.parse(geojson) as { features: GeoFeature[] }).features.filter((f) => f.geometry);
  return features.map((f) => {
    const g = f.geometry as { type: string; coordinates: never };
    const polys = g.type === "MultiPolygon" ? (g.coordinates as never[][]) : [g.coordinates as never[]];
    return { osmId: f.properties.osm_id ?? 0, rings: polys.flatMap((poly) => toPixelRings(poly, x, y)) };
  });
}

// a tile's buildings as geometry, which the map draws at whatever zoom it is at, so edges stay sharp however far it is zoomed in
export function vectorize(geojson: string, x: number, y: number): VectorTile {
  return {
    kind: "vector",
    x,
    y,
    buildings: parseBuildings(geojson, x, y).map((b) => ({
      osmId: b.osmId,
      rings: b.rings,
      edges: b.rings.flatMap((ring) => realEdges(ring)),
    })),
  };
}

export class HfDataset implements DatasetProvider {
  readonly id: string;
  readonly label: string;
  readonly imagery: TileSource<RgbaTile>;
  readonly groundTruth: TileSource<VectorTile>;
  readonly coverage: TileSource<RgbaTile>;
  private readonly index: Promise<DatasetIndex>;

  constructor(private readonly spec: HfDatasetSpec) {
    this.id = spec.id;
    this.label = spec.label;
    this.index = this.load();
    this.imagery = { id: `${spec.id}/imagery`, label: "Dataset imagery", getTile: (k) => this.imageTile(k) };
    this.coverage = {
      id: `${spec.id}/coverage`,
      label: "Outside the dataset",
      getTile: async (k) => ((await this.index).tiles.has(tileKeyId(k)) ? null : OUTSIDE_TILE),
    };
    this.groundTruth = { id: `${spec.id}/gt`, label: "Ground truth", getTile: (k) => this.vectorTile(k) };
  }

  private async load(): Promise<DatasetIndex> {
    const { repo, revision } = this.spec;
    const paths = this.spec.files ?? KNOWN_FILES[`${repo}@${revision}`];
    if (!paths) throw new Error(`no file list for ${repo}@${revision}: add \`files\` to its manifest entry`);
    // two steps per file: opening it, then reading its tile columns
    return withTask("Loading dataset index", paths.length * 2, async (task) => {
      const files = await Promise.all(
        paths.map(async (p) => {
          const file = await openParquet({ kind: "url", url: hfResolveUrl(repo, revision, p) });
          task.tick();
          return file;
        }),
      );
      return buildIndex(files, () => {
        task.tick();
      });
    });
  }

  async listProjects(): Promise<readonly ProjectInfo[]> {
    return (await this.index).projects;
  }

  async tileXY(projectId: number): Promise<readonly (readonly [number, number])[]> {
    return (await this.index).tileXY.get(projectId) ?? [];
  }

  private async cell(key: TileKey, column: string): Promise<unknown> {
    const loc = (await this.index).tiles.get(tileKeyId(key));
    if (!loc) return null;
    const [row] = await readRows(loc.file, [column], loc.row, loc.row + 1, column === "image");
    return row?.[column] ?? null;
  }

  private async imageTile(key: TileKey): Promise<RgbaTile | null> {
    const image = (await this.cell(key, "image")) as { bytes?: Uint8Array } | null;
    return image?.bytes ? decodeImagery(image.bytes) : null;
  }

  private async vectorTile(key: TileKey): Promise<VectorTile | null> {
    const geojson = await this.cell(key, "label_geojson");
    return typeof geojson === "string" ? vectorize(geojson, key.x, key.y) : null;
  }
}
