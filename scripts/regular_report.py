"""What regularising changes: a self-contained HTML report (and the numbers as JSON and CSV) comparing outlines before and after.

Labels: the labels of `--before` against the labels of `--after`, a dataset version made with the `regular` step (e.g. v0.3 against outputs/v0.4), on the
tiles both have; without `--after`, the step is applied to the labels of `--before` here (a test before the pipeline has run). `--sample N` picks N random
tiles of `--before` (seeded by `--seed`; 200 with seed 0 are the tiles the step was tested on).

Predictions: `--predictions PLAIN REGULAR`, two prediction folders (`<root>/predictions/<id>`) of the same model on the same tiles, without and with
`make-predictions --regularise`, both scored against the labels of `--before` (the labels of each tile come from there).

For each set of outlines it reports vertices per building (exterior, closing vertex not counted), orthogonality (polymetrics: share of exterior edges within
its tolerance of the main axis), area, and against a reference: PQ, SQ, RQ (one-to-one matches at IoU >= 0.5), PoLiS in metres, and pixel IoU and F1 of the
outlines rasterised on a 512 px grid.

    uv run python scripts/regular_report.py --before v0.3 --sample 200 --predictions outputs/regular_report/sample_predictions/predictions/{plain,regular}
    uv run python scripts/regular_report.py --before v0.3 --after outputs/v0.4 --out outputs/regular_report_full
"""

import argparse
import base64
import csv
import html
import io
import json
import multiprocessing as mp
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import shapely
from polymetrics.matching import match
from polymetrics.shape import _ORTHO_TOL_DEG, _polygon_orthogonality
from PIL import Image
from rasterio.features import rasterize

from pipeline.layout import Dataset, from_pieces, open_dataset
from pipeline.steps.regular import regular
from predictions.geo import mercator, pixels
from predictions.score import IOU_THRESHOLD, polis

GRID = 512
DATASET_REPO = "LundAISociety/hot-building-segmentation"

type Key = tuple[int, int, int]


# ---------------------------------------------------------------- one tile


def _polygons(geoms: Iterable[shapely.Geometry]) -> list[shapely.Polygon]:
    """The polygons of all `geoms`, multipolygons split into their parts."""
    return [p for g in _buildings(geoms) for p in shapely.get_parts(g)]


def _buildings(geoms: Iterable[shapely.Geometry]) -> list[shapely.Geometry]:
    """One (multi)polygon per building or prediction instance, as `predictions.score` matches them; what else making it valid leaves is dropped."""
    out = []
    for g in geoms:
        g = g if shapely.is_valid(g) else shapely.make_valid(g)
        parts = [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty]
        if parts:
            out.append(parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts))
    return out


def _latitude(y: int) -> float:
    return float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + 0.5) / 2**19)))))


def _mask(polys: list[shapely.Geometry], x: int, y: int) -> np.ndarray:
    shapes = [shapely.transform(p, lambda c: pixels(c, x, y, GRID)) for p in polys]
    return np.asarray(rasterize(shapes, out_shape=(GRID, GRID), dtype="uint8"), bool) if shapes else np.zeros((GRID, GRID), bool)


def shape_stats(buildings: list[shapely.Geometry], y: int) -> dict[str, list[float]]:
    """Per building: exterior vertices (summed over its parts), parts, orthogonality (mean over its parts) and ground area in m²."""
    ground = np.cos(np.radians(_latitude(y))) ** 2  # a mercator m² is cos²(lat) ground m²
    parts = [shapely.get_parts(shapely.transform(b, mercator)) for b in buildings]
    return {
        "vertices": [sum(len(p.exterior.coords) - 1 for p in ps) for ps in parts],
        "parts": [len(ps) for ps in parts],
        "orthogonality": [float(np.mean([_polygon_orthogonality(p, _ORTHO_TOL_DEG) for p in ps])) for ps in parts],
        "area": [sum(p.area for p in ps) * ground for ps in parts],
    }


def compare(task: tuple[list[bytes], list[bytes], int, int]) -> dict[str, Any]:
    """`a` (WKB) scored against the reference `b` on tile (x, y): matching, PoLiS, pixel IoU and F1, and the per-building shape of both."""
    a_wkb, b_wkb, x, y = task
    a, b = _buildings(shapely.from_wkb(w) for w in a_wkb), _buildings(shapely.from_wkb(w) for w in b_wkb)
    out: dict[str, Any] = {"a": shape_stats(a, y), "b": shape_stats(b, y), "n_a": len(a), "n_b": len(b), "pair_iou": []}
    ma, mb = _mask(a, x, y), _mask(b, x, y)
    tp, fp, fn = int((ma & mb).sum()), int((ma & ~mb).sum()), int((~ma & mb).sum())
    out["pixel_iou"] = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    out["pixel_f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    out["tp"], out["fp"], out["fn"] = 0, len(a), len(b)
    out["pq"] = out["sq"] = out["rq"] = out["polis"] = None
    if a and b:
        ga = gpd.GeoDataFrame(geometry=[shapely.transform(p, mercator) for p in a], crs=3857)
        gb = gpd.GeoDataFrame(geometry=[shapely.transform(p, mercator) for p in b], crs=3857)
        m = match(ga, gb, IOU_THRESHOLD)
        ious = [float(m.iou_matrix[i, j]) for i, j in zip(m.pred_idx, m.truth_idx, strict=True)]
        ground = np.cos(np.radians(_latitude(y)))
        out["pair_iou"] = ious
        out["polis"] = float(np.mean([polis(ga.geometry.iloc[i], gb.geometry.iloc[j]) * ground for i, j in zip(m.pred_idx, m.truth_idx, strict=True)])) if ious else None
        out["tp"], out["fp"], out["fn"] = len(ious), len(a) - len(ious), len(b) - len(ious)
    if out["tp"] + out["fp"] + out["fn"]:
        out["rq"] = out["tp"] / (out["tp"] + (out["fp"] + out["fn"]) / 2)
        out["sq"] = float(np.mean(out["pair_iou"])) if out["pair_iou"] else 0.0
        out["pq"] = out["sq"] * out["rq"]
    return out


# ---------------------------------------------------------------- inputs


def dataset(spec: str) -> Dataset:
    return open_dataset(f"hub:{DATASET_REPO}@{spec}" if re.fullmatch(r"v\d+(\.\d+)*", spec) else spec)


def _row_of(ds: Dataset) -> dict[Key, int]:
    k = ds.keys
    return {key: i for i, key in enumerate(zip(k["project_id"].to_pylist(), k["tile_x"].to_pylist(), k["tile_y"].to_pylist(), strict=True))}


def _wkb(buildings) -> list[bytes]:
    return [shapely.to_wkb(b.geometry) for b in buildings]


def label_pairs(before: Dataset, after: Dataset | None, rows: list[int]) -> tuple[list[Key], list[list[bytes]], list[list[bytes]]]:
    """Keys, and the labels before and after of each tile in `rows` of `before` (that `after` has)."""
    keys, a, b = [], [], []
    if after is None:
        for tile in before.tiles(rows):
            keys.append(tile.meta.key)
            b.append(_wkb(tile.buildings))
            a.append(_wkb(regular(tile.image, tile.buildings, tile.meta).buildings))
        return keys, a, b
    row_after = _row_of(after)
    found = {}
    for row in before.rows(rows):
        key = (row["project_id"], row["tile_x"], row["tile_y"])
        if key in row_after:
            found[key] = _wkb(from_pieces(row["labels"]))
    by_after = sorted(found, key=row_after.__getitem__)
    for key, row in zip(by_after, after.rows(row_after[k] for k in by_after), strict=True):
        keys.append(key)
        b.append(found[key])
        a.append(_wkb(from_pieces(row["labels"])))
    return keys, a, b


def prediction_wkb(folder: Path) -> dict[Key, list[bytes]]:
    t = pq.read_table(folder / "polygons.parquet", columns=["project_id", "tile_x", "tile_y", "instances"]).to_pylist()
    return {(r["project_id"], r["tile_x"], r["tile_y"]): [i["geometry"] for i in r["instances"]] for r in t}


def labels_of(ds: Dataset, keys: list[Key]) -> dict[Key, list[bytes]]:
    rows = _row_of(ds)
    wanted = sorted((rows[k], k) for k in keys if k in rows)
    return {k: _wkb(from_pieces(r["labels"])) for (_, k), r in zip(wanted, ds.rows(i for i, _ in wanted), strict=True)}


# ---------------------------------------------------------------- summary


def _flat(results: list[dict], side: str, field: str) -> np.ndarray:
    return np.array([v for r in results for v in r[side][field]], float)


def shape_summary(results: list[dict], side: str) -> dict[str, float | None]:
    """The per-building shape of `side`, pooled over all buildings."""
    v, o, ar = _flat(results, side, "vertices"), _flat(results, side, "orthogonality"), _flat(results, side, "area")
    return {
        "tiles": len(results),
        "buildings": int(len(v)),
        "vertices_mean": float(v.mean()) if len(v) else None,
        "vertices_median": float(np.median(v)) if len(v) else None,
        "multipart_share": float(np.mean(_flat(results, side, "parts") > 1)) if len(v) else None,
        "orthogonality": float(o.mean()) if len(o) else None,
        "area_m2_total": float(ar.sum()),
    }


def score_summary(results: list[dict]) -> dict[str, float | None]:
    """The scores of `a` against `b`: pooled over buildings, and means over the tiles."""

    def mean(field: str) -> float | None:
        values = [r[field] for r in results if r[field] is not None]
        return float(np.mean(values)) if values else None

    tp, fp, fn = (sum(r[k] for r in results) for k in ("tp", "fp", "fn"))
    ious = np.array([v for r in results for v in r["pair_iou"]])
    sq = float(ious.mean()) if len(ious) else 0.0
    rq = tp / (tp + (fp + fn) / 2) if tp + fp + fn else 0.0
    return {
        "pq_tile_mean": mean("pq"),
        "sq_tile_mean": mean("sq"),
        "rq_tile_mean": mean("rq"),
        "pq_pooled": sq * rq,
        "sq_pooled": sq,
        "rq_pooled": rq,
        "polis_m": mean("polis"),
        "pixel_iou": mean("pixel_iou"),
        "pixel_f1": mean("pixel_f1"),
        "matched_iou_median": float(np.median(ious)) if len(ious) else None,
        "matched_iou_p5": float(np.percentile(ious, 5)) if len(ious) else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ---------------------------------------------------------------- figures


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def histograms(series: dict[str, np.ndarray], title: str, bins, xlabel: str) -> str:
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for name, values in series.items():
        ax.hist(np.clip(values, bins[0], bins[-1]), bins=bins, histtype="step", linewidth=1.6, label=f"{name} (n={len(values)})", density=True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.legend()
    return _png(fig)


def _draw(ax, polys: list[shapely.Polygon], x: int, y: int, colour: str, width: float) -> None:
    for p in polys:
        for ring in [p.exterior, *p.interiors]:
            c = pixels(np.asarray(ring.coords), x, y, GRID)
            ax.plot(c[:, 0], c[:, 1], color=colour, linewidth=width)
            ax.scatter(c[:-1, 0], c[:-1, 1], color=colour, s=4)


def example(image: np.ndarray, key: Key, layers: list[tuple[str, list[bytes], str]], caption: str) -> str:
    _, x, y = key
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 4.4))
    for ax, (name, wkb, colour) in zip(np.atleast_1d(axes), layers, strict=True):
        ax.imshow(Image.fromarray(image).resize((GRID, GRID)))
        _draw(ax, _polygons(shapely.from_wkb(w) for w in wkb), x, y, colour, 1.2)
        ax.set_title(name)
        ax.set_xlim(0, GRID)
        ax.set_ylim(GRID, 0)
        ax.axis("off")
    fig.suptitle(caption, fontsize=9)
    return _png(fig)


def images(ds: Dataset, keys: list[Key]) -> dict[Key, np.ndarray]:
    rows = _row_of(ds)
    wanted = sorted((rows[k], k) for k in keys if k in rows)
    return {k: t.image for (_, k), t in zip(wanted, ds.tiles(i for i, _ in wanted), strict=True)}


def _pick(results: list[dict], n: int, seed: int) -> list[int]:
    """Examples: the tiles that changed most (lowest PQ with >= 3 buildings) and some random ones with buildings."""
    busy = [i for i, r in enumerate(results) if r["n_b"] >= 3 and r["pq"] is not None]
    worst = sorted(busy, key=lambda i: results[i]["pq"])[: n // 2]
    rest = [i for i in busy if i not in worst]
    return worst + random.Random(seed).sample(rest, min(n - len(worst), len(rest)))


# ---------------------------------------------------------------- report


def _table(rows: dict[str, dict[str, Any]], fields: list[tuple[str, str, str]]) -> str:
    head = "".join(f"<th>{html.escape(n)}</th>" for n in rows)
    body = []
    for field, label, fmt in fields:
        cells = []
        for r in rows.values():
            v = r.get(field)
            cells.append("<td>–</td>" if v is None else f"<td>{v:{fmt}}</td>")
        body.append(f"<tr><th class=l>{html.escape(label)}</th>{''.join(cells)}</tr>")
    return f"<table><tr><th></th>{head}</tr>{''.join(body)}</table>"


SHAPE = [
    ("tiles", "tiles", ",d"),
    ("buildings", "buildings", ",d"),
    ("vertices_mean", "vertices per building, mean", ".2f"),
    ("vertices_median", "vertices per building, median", ".1f"),
    ("multipart_share", "share of buildings in several parts", ".3f"),
    ("orthogonality", "orthogonality (edges on the main axis)", ".3f"),
    ("area_m2_total", "total area m²", ",.0f"),
]
SCORE = [
    ("pq_pooled", "PQ (pooled over buildings)", ".4f"),
    ("sq_pooled", "SQ = mean IoU of matches", ".4f"),
    ("rq_pooled", "RQ", ".4f"),
    ("pq_tile_mean", "PQ (mean of tiles)", ".4f"),
    ("polis_m", "PoLiS m (mean of tiles)", ".3f"),
    ("pixel_iou", "pixel IoU of outlines (mean of tiles)", ".4f"),
    ("pixel_f1", "pixel F1 of outlines (mean of tiles)", ".4f"),
    ("matched_iou_median", "IoU of a matched building, median", ".4f"),
    ("matched_iou_p5", "IoU of a matched building, 5th percentile", ".4f"),
    ("tp", "matched", ",d"),
    ("fp", "unmatched (scored set)", ",d"),
    ("fn", "unmatched (reference)", ",d"),
]

CSS = """body{font-family:-apple-system,Helvetica,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}
table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}th.l{text-align:left;font-weight:normal}
th{background:#f4f4f4}img{max-width:100%}.note{color:#555;font-size:.92em}h2{margin-top:2em;border-bottom:1px solid #ddd}"""


def write_tiles_csv(path: Path, keys: list[Key], results: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["project_id", "tile_x", "tile_y", "n_a", "n_b", "tp", "fp", "fn", "pq", "sq", "rq", "polis", "pixel_iou", "vertices_a", "vertices_b"])
        for k, r in zip(keys, results, strict=True):
            w.writerow([*k, r["n_a"], r["n_b"], r["tp"], r["fp"], r["fn"], r["pq"], r["sq"], r["rq"], r["polis"], r["pixel_iou"], sum(r["a"]["vertices"]), sum(r["b"]["vertices"])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", default="v0.3", help="dataset version with the labels before (a tag, hub:<repo>@<revision> or a folder); also the labels the predictions are scored on")
    parser.add_argument("--after", help="dataset version made with the regular step (default: apply the step to --before here)")
    parser.add_argument("--sample", type=int, default=0, help="N random tiles of --before (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--predictions", nargs=2, type=Path, metavar=("PLAIN", "REGULAR"), help="prediction folders without and with --regularise")
    parser.add_argument("--examples", type=int, default=6, help="example tiles per section")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("outputs/regular_report"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    before = dataset(args.before)
    after = dataset(args.after) if args.after else None
    rows = sorted(random.Random(args.seed).sample(range(len(before)), args.sample)) if args.sample else list(range(len(before)))
    after_name = args.after or f"{args.before} + regular step"
    print(f"labels: {len(rows)} tiles of {args.before} against {after_name}", flush=True)
    keys, a, b = label_pairs(before, after, rows)
    numbers: dict[str, Any] = {"before": args.before, "after": after_name, "sample": args.sample, "seed": args.seed}
    sections = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        labels = pool.map(compare, [(ai, bi, k[1], k[2]) for ai, bi, k in zip(a, b, keys, strict=True)], chunksize=16)
        write_tiles_csv(args.out / "labels_tiles.csv", keys, labels)
        numbers["labels"] = {"before": shape_summary(labels, "b"), "after": shape_summary(labels, "a"), "after_vs_before": score_summary(labels)}
        removed = sum(r["n_b"] for r in labels) - sum(r["n_a"] for r in labels)
        cols = {f"before ({args.before})": numbers["labels"]["before"], "after (regular)": {**numbers["labels"]["after"], **numbers["labels"]["after_vs_before"]}}
        area_ratio = [x / y for r in labels for x, y in [(sum(r["a"]["area"]), sum(r["b"]["area"]))] if y > 0]
        figs = [
            histograms({"before": _flat(labels, "b", "vertices"), "after": _flat(labels, "a", "vertices")}, "vertices per building", np.arange(3, 41), "vertices (clipped at 40)"),
            histograms({"before": _flat(labels, "b", "orthogonality"), "after": _flat(labels, "a", "orthogonality")}, "orthogonality per building", np.linspace(0, 1, 21), "share of edges on the main axis"),
            histograms({"matched buildings": np.array([v for r in labels for v in r["pair_iou"]])}, "IoU of each building with its old outline", np.linspace(0.5, 1, 26), "IoU"),
            histograms({"tiles with labels": np.array(area_ratio)}, "label area after / before, per tile", np.linspace(0.8, 1.2, 41), "ratio (clipped)"),
        ]
        pick = _pick(labels, args.examples, args.seed)
        pics = images(before, [keys[i] for i in pick])
        examples = [
            example(pics[keys[i]], keys[i], [("before", b[i], "#ff3030"), ("after", a[i], "#00e5ff")], f"{keys[i]}  PQ after vs before {labels[i]['pq']:.3f}, vertices {sum(labels[i]['b']['vertices'])} → {sum(labels[i]['a']['vertices'])}")
            for i in pick
        ]
        sections.append(
            f"<h2>Labels: {html.escape(args.before)} → {html.escape(after_name)}</h2>"
            f"<p class=note>The after outlines are scored against the before outlines as the reference. {removed:,} of {numbers['labels']['before']['buildings']:,} buildings were removed (slivers under the recipe's minimum area, or covered by others).</p>"
            + _table(cols, SHAPE + SCORE)
            + "".join(f"<img src='data:image/png;base64,{f}'>" for f in figs)
            + "<h3>Examples (red before, cyan after; the first ones changed most)</h3>"
            + "".join(f"<img src='data:image/png;base64,{e}'>" for e in examples)
        )

        if args.predictions:
            plain, reg = (prediction_wkb(f) for f in args.predictions)
            pkeys = sorted(set(plain) & set(reg))
            truth = labels_of(before, pkeys)
            pkeys = [k for k in pkeys if k in truth]
            print(f"predictions: {len(pkeys)} tiles", flush=True)
            vs_plain = pool.map(compare, [(plain[k], truth[k], k[1], k[2]) for k in pkeys], chunksize=8)
            vs_reg = pool.map(compare, [(reg[k], truth[k], k[1], k[2]) for k in pkeys], chunksize=8)
            reg_plain = pool.map(compare, [(reg[k], plain[k], k[1], k[2]) for k in pkeys], chunksize=8)
            write_tiles_csv(args.out / "predictions_plain_tiles.csv", pkeys, vs_plain)
            write_tiles_csv(args.out / "predictions_regular_tiles.csv", pkeys, vs_reg)
            numbers["predictions"] = {
                "labels": shape_summary(vs_plain, "b"),
                "plain": shape_summary(vs_plain, "a"),
                "regular": shape_summary(vs_reg, "a"),
                "plain_vs_labels": score_summary(vs_plain),
                "regular_vs_labels": score_summary(vs_reg),
                "regular_vs_plain": score_summary(reg_plain),
            }
            p = numbers["predictions"]
            cols = {
                f"labels ({args.before})": p["labels"],
                "plain vs labels": {**p["plain"], **p["plain_vs_labels"]},
                "regular vs labels": {**p["regular"], **p["regular_vs_labels"]},
                "regular vs plain": {**p["regular"], **p["regular_vs_plain"]},
            }
            figs = [
                histograms({"labels": _flat(vs_plain, "b", "vertices"), "plain": _flat(vs_plain, "a", "vertices"), "regular": _flat(vs_reg, "a", "vertices")}, "vertices per building", np.arange(3, 41), "vertices (clipped at 40)"),
                histograms({"labels": _flat(vs_plain, "b", "orthogonality"), "plain": _flat(vs_plain, "a", "orthogonality"), "regular": _flat(vs_reg, "a", "orthogonality")}, "orthogonality per building", np.linspace(0, 1, 21), "share of edges on the main axis"),
            ]
            pick = _pick(reg_plain, args.examples, args.seed)
            pics = images(before, [pkeys[i] for i in pick])
            examples = [
                example(pics[pkeys[i]], pkeys[i], [("labels", truth[pkeys[i]], "#ffd400"), ("plain", plain[pkeys[i]], "#ff3030"), ("regular", reg[pkeys[i]], "#00e5ff")], f"{pkeys[i]}  PQ vs labels: plain {vs_plain[i]['pq'] or 0:.3f}, regular {vs_reg[i]['pq'] or 0:.3f}")
                for i in pick
                if pkeys[i] in pics
            ]
            sections.append(
                f"<h2>Predictions: {html.escape(args.predictions[0].name)} vs {html.escape(args.predictions[1].name)}</h2>"
                f"<p class=note>{html.escape(str(args.predictions[0]))} and {html.escape(str(args.predictions[1]))}, scored against the labels of {html.escape(args.before)}. The pixel IoU here is of the polygons, not the mask channel (which regularising does not change).</p>"
                + _table(cols, SHAPE + SCORE)
                + "".join(f"<img src='data:image/png;base64,{f}'>" for f in figs)
                + "<h3>Examples (yellow labels, red plain, cyan regular; the first ones changed most)</h3>"
                + "".join(f"<img src='data:image/png;base64,{e}'>" for e in examples)
            )

    (args.out / "metrics.json").write_text(json.dumps(numbers, indent=1))
    page = f"<!doctype html><meta charset=utf-8><title>What regularising changes</title><style>{CSS}</style><h1>What regularising changes</h1>" + "".join(sections)
    (args.out / "report.html").write_text(page)
    print(f"wrote {args.out / 'report.html'}, metrics.json and the per-tile CSVs", flush=True)


if __name__ == "__main__":
    main()
