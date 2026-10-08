import { fromArrayBuffer } from "geotiff";
import { expect, it } from "vitest";

import { foreground } from "@/core/diff";

import { readRows } from "../parquet";
import { HfDataset } from "./dataset";

// hits the network: run with `pnpm test:net`
it(
  "indexes the dataset and draws ground truth that covers what the stored mask does",
  { timeout: 120_000 },
  async () => {
    const ds = new HfDataset({
      id: "v0",
      label: "v0",
      repo: "LundAISociety/hot-building-segmentation",
      revision: "v0",
    });
    const projects = await ds.listProjects();
    expect(projects.reduce((n, p) => n + p.tiles, 0)).toBe(72363);
    const p = projects[Math.floor(projects.length / 3)]!;
    const xy = (await ds.tileXY(p.id))[Math.floor(p.tiles / 2)]!;
    const key = { projectId: p.id, x: xy[0], y: xy[1] };
    const gt = await ds.groundTruth.getTile(key);
    expect(gt).not.toBeNull();
    const loc = (
      await (ds as unknown as { index: Promise<{ tiles: Map<string, { file: never; row: number }> }> }).index
    ).tiles.get(`${key.projectId}/${key.x}/${key.y}`)!;
    const [r] = await readRows(loc.file, ["mask"], loc.row, loc.row + 1, true);
    const bytes = (r!.mask as { bytes: Uint8Array }).bytes;
    const img = await (await fromArrayBuffer(bytes.slice().buffer)).getImage();
    const m = (await img.readRasters({ interleave: true })) as Uint8Array;
    let inter = 0,
      uni = 0;
    const mine = foreground(gt);
    mine.forEach((v, i) => {
      const a = v > 0,
        b = (m[i] ?? 0) > 0;
      if (a && b) inter++;
      if (a || b) uni++;
    });
    console.log(
      "project",
      p.id,
      p.name,
      "tile",
      key,
      "buildings",
      gt!.buildings.length,
      "IoU",
      uni ? inter / uni : 1,
      "px",
      uni,
    );
    expect(uni ? inter / uni : 1).toBeGreaterThan(0.99);
  },
);
