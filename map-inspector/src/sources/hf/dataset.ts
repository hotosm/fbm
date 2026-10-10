import { withTask } from "@/core/activity";
import { realEdges } from "@/core/geometry";
import { OUTSIDE_TILE } from "@/core/outside";
import { type RgbaTile, type VectorTile } from "@/core/raster";
import { TILE_PX, type TileKey, tileKeyId, toTile } from "@/core/tile";
import { parseWkb } from "@/core/wkb";

import { decodeImagery } from "../imagery";
import { openParquet, type ParquetFile, readRows } from "../parquet";
import { type DatasetProvider, type ProjectInfo, type TileSource } from "../types";

// a dataset version is a folder of files at some base URL: `manifest.json` and the tile files it lists. On the hub that is the
// repo at a revision; a local folder is served the same way
export interface HfDatasetSpec {
  readonly id: string;
  readonly label: string;
  readonly base: string; // ends with "/"
  readonly version?: number; // the dataset version number, when the manifest says
}

interface Manifest {
  readonly format: number;
  readonly dataset: { readonly version: number; readonly tiles: number };
  readonly projects: Readonly<Record<string, { name: string; country: string; imagery_url: string; tiles: number }>>;
  readonly tile_files: readonly { path: string; split: string; rows: number }[];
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

// the one layout this reads is format 2 of the dataset (see pipeline/layout.py in the dataset repo's code)
const FORMAT = 2;

async function loadManifest(base: string): Promise<Manifest> {
  const res = await fetch(`${base}manifest.json`);
  if (!res.ok) throw new Error(`${base}manifest.json: HTTP ${res.status}`);
  const manifest = (await res.json()) as Manifest;
  if (manifest.format !== FORMAT)
    throw new Error(`${base}manifest.json has format ${manifest.format}, this reads format ${FORMAT}`);
  return manifest;
}

// where every tile lives: one pass over the key columns of each tile file, which are small
async function buildIndex(
  manifest: Manifest,
  files: readonly ParquetFile[],
  onFile: () => void,
): Promise<DatasetIndex> {
  const tiles = new Map<string, TileLocation>();
  const tileXY = new Map<number, [number, number][]>();
  await Promise.all(
    files.map(async (file) => {
      const rows = await readRows(file, ["project_id", "tile_x", "tile_y"], 0, file.numRows);
      onFile();
      rows.forEach((r, row) => {
        const projectId = Number(r.project_id);
        const x = Number(r.tile_x);
        const y = Number(r.tile_y);
        tiles.set(tileKeyId({ projectId, x, y }), { file, row });
        let xy = tileXY.get(projectId);
        if (!xy) tileXY.set(projectId, (xy = []));
        xy.push([x, y]);
      });
    }),
  );
  const projects = Object.entries(manifest.projects).map(([id, p]) => ({
    id: Number(id),
    name: p.name,
    country: p.country,
    tiles: p.tiles,
    imageryUrl: p.imagery_url,
  }));
  projects.sort((a, b) => b.tiles - a.tiles);
  return { tiles, projects, tileXY };
}

export interface StoredBuilding {
  readonly osmId: number;
  readonly geometry: Uint8Array; // WKB, lon/lat
}

// a tile's buildings as drawable geometry: rings in the pixels of tile (x, y). Holes are rings of their own (drawn even-odd), and
// `edges` are the outline without the cuts along the tile border, which the dataset made when it cut buildings to their tile
export function vectorize(buildings: readonly StoredBuilding[], x: number, y: number): VectorTile {
  return {
    kind: "vector",
    x,
    y,
    buildings: buildings.map((b) => {
      const rings = parseWkb(b.geometry).flatMap((polygon) =>
        polygon.map((ring) =>
          ring.map(([lonDeg, latDeg]) => {
            const t = toTile(latDeg, lonDeg);
            return [(t.x - x) * TILE_PX, (t.y - y) * TILE_PX] as const;
          }),
        ),
      );
      return { osmId: b.osmId, rings, edges: rings.flatMap((ring) => realEdges(ring)) };
    }),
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
    const manifest = await loadManifest(this.spec.base);
    // two steps per file: opening it, then reading its tile keys
    return withTask("Loading dataset index", manifest.tile_files.length * 2, async (task) => {
      const files = await Promise.all(
        manifest.tile_files.map(async (f) => {
          const file = await openParquet({ kind: "url", url: `${this.spec.base}${f.path}` });
          task.tick();
          return file;
        }),
      );
      return buildIndex(manifest, files, () => {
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
    const [row] = await readRows(loc.file, [column], loc.row, loc.row + 1, true);
    return row?.[column] ?? null;
  }

  private async imageTile(key: TileKey): Promise<RgbaTile | null> {
    // the image column is the Hugging Face Image type: a struct of the encoded bytes and a path
    const image = (await this.cell(key, "image")) as { bytes?: unknown } | null;
    return image?.bytes instanceof Uint8Array ? decodeImagery(image.bytes) : null;
  }

  private async vectorTile(key: TileKey): Promise<VectorTile | null> {
    const labels = await this.cell(key, "labels");
    if (!Array.isArray(labels)) return null;
    const stored = (labels as { osm_id: bigint; geometry: Uint8Array }[]).map((b) => ({
      osmId: Number(b.osm_id),
      geometry: b.geometry,
    }));
    return vectorize(stored, key.x, key.y);
  }
}
