"""The seam-free evaluation: every building counted, none cut at a tile edge.

The scorer of `generate-predictions` counts the buildings inside a tile's inner part (it drops the labels that touch a tile edge, about half of them). This script counts all of them:
the polygons are made from the STORED channels of a prediction set, stitched into one map per project (blocks of BLOCK x BLOCK tiles with MARGIN px around them), so a house on a tile
edge is one polygon; the labels are joined across tiles by osm_id; a polygon matches a label at IoU > 0.5 (whole building to whole building, per project); the counts go to the tile that holds
the label's centre (a false positive: the polygon's centre); the metrics are the scorer's (mean over projects of each project's PQ, weight sqrt of the labels).

`--merge` joins polygons that nearly touch across a tile seam (gap <= 1 px, joined shape compact: area / convex hull >= 0.85), which gives back about half of what a run with one window per
tile (`generate-predictions --aligned`) loses against the strided windows. Both numbers are printed. Chosen on validation; it is a rule to build on, not a tuned one.

    uv run --with torch --with transformers python scripts/seam_eval.py <prediction id> --predictions <folder with <id>/channels.parquet> --dataset <folder of the dataset, with tiles/>
        --weights <decoder.pt or hub:...> [--splits validation,test] [--workers 8]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import shapely
from polymetrics.matching import match
from shapely.geometry import MultiPolygon
from shapely.strtree import STRtree

from predictions import regular
from predictions.format import SIZE, unpack
from predictions.geo import pixels
from predictions.models._common import fetch
from predictions.models.by_dataset import ByDataset
from predictions.repolygon import tile_xy

BLOCK, MARGIN = 8, 128  # tiles per side of a block, and the px around it that the polygons of its buildings may reach
_G: dict = {}


def block(task: tuple[int, int]) -> list:
    """Polygons (in px of the project's picture) of the buildings whose centre lies in the core of one block."""
    bx, by = task
    maps, model = _G["maps"], _G["model"]
    h, w = maps.shape[1:]
    x0, y0, x1, y1 = bx * BLOCK * SIZE, by * BLOCK * SIZE, min((bx + 1) * BLOCK * SIZE, w), min((by + 1) * BLOCK * SIZE, h)
    a0, b0, a1, b1 = max(x0 - MARGIN, 0), max(y0 - MARGIN, 0), min(x1 + MARGIN, w), min(y1 + MARGIN, h)
    found = model.instances(maps[:, b0:b1, a0:a1])
    if not found.labels.any():
        return []
    s = found.labels.shape[-1] / (a1 - a0)
    shapes = regular.outlines(found.labels, model.regularise) if model.regularise else regular.pixel_outlines(found.labels, model.simplify_px)
    out = []
    for _, g in shapes:
        g = shapely.transform(MultiPolygon(regular.polygons(shapely.make_valid(g))), lambda c: c / s + (a0, b0))
        if not g.is_empty and x0 <= g.centroid.x < x1 and y0 <= g.centroid.y < y1:
            out.append(g)
    return out


def merge_seams(preds: list, d: float = 1.0, s: float = 0.85) -> list:
    """Join polygons that nearly touch (gap <= d px) at a tile seam when the joined shape is compact (area / convex hull >= s); greedy, the most compact first."""
    tree = STRtree(preds)
    cand = []
    for i, g in enumerate(preds):
        for j in tree.query(g.buffer(d)):
            if j <= i or g.distance(preds[j]) > d:
                continue
            c = g.buffer(d).intersection(preds[j].buffer(d)).centroid
            if c.is_empty or min(c.x % SIZE, SIZE - c.x % SIZE) > 3 and min(c.y % SIZE, SIZE - c.y % SIZE) > 3:
                continue  # not at a seam
            u = shapely.union_all([g, preds[j]]).buffer(d).buffer(-d)
            if u.area / max(u.convex_hull.area, 1e-9) >= s:
                cand.append((u.area / u.convex_hull.area, i, j))
    parent = list(range(len(preds)))
    geom = dict(enumerate(preds))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for _, i, j in sorted(cand, reverse=True):
        a, b = find(i), find(j)
        if a == b:
            continue
        u = shapely.union_all([geom[a], geom[b]]).buffer(d).buffer(-d)
        if u.area / max(u.convex_hull.area, 1e-9) >= s:
            parent[b] = a
            geom[a] = u
    return [geom[i] for i in range(len(preds)) if find(i) == i]


def metrics(counts: np.ndarray, projects: np.ndarray) -> dict[str, float]:
    """The scorer's headline metrics from per-tile counts (tile, [tp, fp, fn, sum iou]): per project, then the mean weighted by sqrt of the project's labels."""
    ids = np.unique(projects)
    tp, fp, fn, iou = np.stack([counts[projects == p].sum(0) for p in ids])[:, :4].T
    with np.errstate(divide="ignore", invalid="ignore"):
        sq, rq = iou / tp, tp / (tp + 0.5 * (fp + fn))
    w = np.sqrt(tp + fn)
    mean = lambda v: float((np.where(np.isfinite(v), v, 0) * w).sum() / (np.isfinite(v) * w).sum())
    return {"pq": mean(sq * rq), "sq": mean(sq), "rq": mean(rq)}


def evaluate(pred_dir: Path, data: Path, model: ByDataset, split: str, workers: int, merge: bool) -> dict[str, dict[str, float]]:
    tiles = pq.read_table(data / "tiles" / f"{split}-00000.parquet", columns=["project_id", "tile_x", "tile_y", "labels"]).to_pylist()
    ch = pq.read_table(pred_dir / "channels.parquet")
    ch = ch.filter(np.array(ch["split"].to_pylist()) == split)
    keys = {(p, *tile_xy(n)): i for i, (p, n) in enumerate(zip(ch["project_id"].to_pylist(), ch["tile_id"].to_pylist(), strict=True))}
    cols = {c: ch[c].to_pylist() for c in model.channels}
    rows = [(t["project_id"], t["tile_x"], t["tile_y"]) for t in tiles]
    row_of = {r: i for i, r in enumerate(rows)}
    variants = ["plain", *(["merged"] if merge else [])]
    counts = {v: np.zeros((len(rows), 4)) for v in variants}
    for p in sorted({r[0] for r in rows}):
        mine = [(x, y) for q, x, y in rows if q == p]
        xmin, ymin = min(x for x, _ in mine), min(y for _, y in mine)
        nx, ny = max(x for x, _ in mine) - xmin + 1, max(y for _, y in mine) - ymin + 1
        maps = np.zeros((len(model.channels), ny * SIZE, nx * SIZE), np.float32)
        for x, y in mine:
            i = keys[(p, x, y)]
            for k, c in enumerate(model.channels):
                maps[k, (y - ymin) * SIZE : (y - ymin + 1) * SIZE, (x - xmin) * SIZE : (x - xmin + 1) * SIZE] = unpack(cols[c][i]).reshape(SIZE, SIZE) / 15.0
        _G.update(maps=maps, model=model)
        with Pool(workers) as pool:  # fork: the maps and the model are inherited
            found = [g for part in pool.map(block, [(bx, by) for bx in range(-(-nx // BLOCK)) for by in range(-(-ny // BLOCK))], chunksize=1) for g in part]
        pieces: dict[int, list] = {}  # the labels of the project, joined by osm_id
        for t in tiles:
            if t["project_id"] == p:
                for lab in t["labels"]:
                    g = shapely.from_wkb(lab["geometry"])
                    g = shapely.transform(g, lambda c, x=t["tile_x"], y=t["tile_y"]: pixels(c, x, y, SIZE) + ((x - xmin) * SIZE, (y - ymin) * SIZE))
                    pieces.setdefault(lab["osm_id"], []).append(g)
        truth = [v[0] if len(v) == 1 else shapely.union_all([a.buffer(0.05) for a in v]).buffer(-0.05) for v in pieces.values()]
        truth = [g for g in truth if not g.is_empty]

        def tile_row(g) -> int | None:
            c = g.centroid
            return row_of.get((p, xmin + int(c.x // SIZE), ymin + int(c.y // SIZE)))

        for v in variants:
            preds = found if v == "plain" else merge_seams(found)
            m = match(gpd.GeoDataFrame(geometry=preds), gpd.GeoDataFrame(geometry=truth), 0.5)
            pi, ti, iou = np.asarray(m.pred_idx, int), np.asarray(m.truth_idx, int), np.asarray(m.iou, float)
            c = counts[v]
            for g_i, g in enumerate(truth):
                if (r := tile_row(g)) is not None and g_i not in set(ti):
                    c[r, 2] += 1
            for k, j in enumerate(ti):
                if (r := tile_row(truth[j])) is not None:
                    c[r, 0] += 1
                    c[r, 3] += iou[k]
            for i, g in enumerate(preds):
                if i not in set(pi) and (r := tile_row(g)) is not None:
                    c[r, 1] += 1
        print(f"{split} project {p}: {len(truth)} labels, {len(found)} polygons", flush=True)
    projects = np.array([r[0] for r in rows])
    return {v: metrics(counts[v], projects) for v in variants}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", help="id of the prediction set")
    ap.add_argument("--predictions", type=Path, required=True, help="the folder that holds <id>/channels.parquet (<out>/predictions of generate-predictions)")
    ap.add_argument("--dataset", type=Path, required=True, help="the dataset folder with tiles/<split>-00000.parquet and the labels")
    ap.add_argument("--weights", required=True, help="the decoder (a file, or hub:<org>/<repo>/<path>): its settings make the polygons")
    ap.add_argument("--splits", default="validation,test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-merge", action="store_true", help="only the polygons as they come from the stitched maps")
    args = ap.parse_args()
    model = ByDataset(fetch(args.weights))
    for split in args.splits.split(","):
        for variant, met in evaluate(args.predictions / args.id, args.dataset, model, split, args.workers, not args.no_merge).items():
            print(f"RESULT {args.id} {split} {variant}: PQ {met['pq']:.4f} SQ {met['sq']:.4f} RQ {met['rq']:.4f}")
