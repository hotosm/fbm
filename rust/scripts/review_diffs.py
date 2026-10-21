"""The buildings where the Rust regular outlines (hotpost) differ most from the Python (predictions.regular), drawn for a visual review,
on the 400 benchmark chips of map-inspector/bench/reference.py.

    uv run python rust/scripts/review_diffs.py [--data DATA] [--out OUT] [--k K]

Three sheets of K crops each, Python in orange and Rust in cyan over the chip, the ground truth dotted in white:
  worst_iou.png   the lowest IoU between the two outlines of a building
  largest.png     the largest area of difference (symmetric difference, px), so big buildings rather than specks
  merges.png      the places where the Rust outlines join buildings into one 8-connected component that the Python keeps apart, or
                  the other way round (what component PQ counts); with the count of each kind
-> OUT/*.png and OUT/cases.json
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from PIL import Image
from rasterio.features import rasterize
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hotpost_py import hotpost
from benchmark_vhr import EIGHT

from inference import postprocess_vector
from predictions import regular

sys.path.insert(0, str(ROOT / "map-inspector" / "bench"))
from reference import FOLDER, MODELS

DATA = ROOT / "outputs" / "browser_poc" / "data"
PAD = 24


def burn(geoms: dict, shape: tuple[int, int]) -> np.ndarray:
    items = [(g, k) for k, g in geoms.items() if not g.is_empty]
    return rasterize(items, out_shape=shape, fill=0, dtype="int32") if items else np.zeros(shape, np.int32)


def joins(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Components of b (8-connected) that hold more than one component of a: their bounding boxes (y0, x0, y1, x1)."""
    ca, _ = ndimage.label(a > 0, EIGHT)
    cb, nb = ndimage.label(b > 0, EIGHT)
    out = []
    for k, sl in enumerate(ndimage.find_objects(cb), 1):
        if sl is None:
            continue
        inside = np.unique(ca[sl][(cb[sl] == k) & (ca[sl] > 0)])
        if len(inside) > 1:
            out.append((sl[0].start, sl[1].start, sl[0].stop, sl[1].stop))
    return out


def draw(ax, img, py, rs, gt, box, title):
    y0, x0, y1, x1 = box
    cy, cx, h = (y0 + y1) / 2, (x0 + x1) / 2, max(y1 - y0, x1 - x0) / 2 + PAD
    ax.imshow(img)
    if gt is not None:
        ax.contour(gt > 0, levels=[0.5], colors="white", linewidths=0.8, linestyles="dotted")
    for geoms, colour in ((py, "#ff9f1c"), (rs, "#2ec4f6")):
        for g in geoms:
            for p in shapely.get_parts(g):
                if p.geom_type != "Polygon":
                    continue
                for ring in (p.exterior, *p.interiors):
                    xy = np.asarray(ring.coords)
                    ax.plot(xy[:, 0], xy[:, 1], color=colour, lw=1.4)
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy + h, cy - h)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def sheet(cases, chips, path, title):
    cols = 4
    rows = max(1, -(-len(cases) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, c in zip(np.ravel(axes), cases):
        ch = chips[c["chip"]]
        sel = c.get("ids")
        py = [g for k, g in ch["py"].items() if sel is None or k in sel]
        rs = [g for k, g in ch["rs"].items() if sel is None or k in sel]
        draw(ax, ch["img"], py, rs, ch["gt"], c["box"], c["label"])
    fig.suptitle(title + "   (Python orange, Rust cyan, ground truth dotted white)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "rust_review")
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args()
    from dataclasses import asdict

    from huggingface_hub import hf_hub_download

    pp = json.loads(Path(hf_hub_download(MODELS, f"{FOLDER}/postprocess.json")).read_text())
    flow = postprocess_vector.Settings.from_pairs([f"{k}={v}" for k, v in pp["settings_used"].items()])
    maps = np.load(a.data / "maps" / "torch.npy", mmap_mode="r")
    gts = np.load(a.data / "gt.npy", mmap_mode="r")
    reg = regular.DEFAULT.describe()
    buildings, merges, splits = [], [], []
    for i in range(len(maps)):
        lab = hotpost.instance_map(np.ascontiguousarray(maps[i]), asdict(flow))
        py = {k: shapely.set_precision(g, 1e-3) for k, g in regular.outlines(lab, regular.DEFAULT).items()}
        rs = {k: shapely.from_wkb(w) for k, w in hotpost.outlines(lab, reg)}
        for k in py.keys() & rs.keys():
            u = shapely.union(py[k], rs[k])
            iou = shapely.intersection(py[k], rs[k]).area / u.area if u.area > 0 else 1.0
            x0, y0, x1, y1 = u.bounds
            buildings.append({"chip": i, "id": int(k), "iou": round(iou, 3), "diff_px": round(shapely.symmetric_difference(py[k], rs[k]).area, 1),
                              "area_px": round(py[k].area, 1), "box": [y0, x0, y1, x1]})
        bp, br = burn(py, lab.shape), burn(rs, lab.shape)
        merges += [{"chip": i, "box": list(b)} for b in joins(bp, br)]  # Rust joins what Python keeps apart
        splits += [{"chip": i, "box": list(b)} for b in joins(br, bp)]  # Python joins what Rust keeps apart
    worst = sorted(buildings, key=lambda b: b["iou"])[: a.k]
    largest = sorted(buildings, key=lambda b: -b["diff_px"])[: a.k]
    rng = np.random.default_rng(0)
    picked = [dict(m, kind="Rust joins") for m in rng.permutation(merges)[: a.k * 3 // 4]]
    picked += [dict(s, kind="Python joins") for s in rng.permutation(splits)[: a.k - len(picked)]]

    need = {c["chip"] for c in worst + largest + picked}
    chips = {}
    for i in need:
        lab = hotpost.instance_map(np.ascontiguousarray(maps[i]), asdict(flow))
        chips[i] = {"img": np.asarray(Image.open(a.data / "chips" / f"{i:03d}.png").convert("RGB").resize(lab.shape[::-1])),
                    "gt": np.asarray(gts[i]), "py": {k: shapely.set_precision(g, 1e-3) for k, g in regular.outlines(lab, regular.DEFAULT).items()},
                    "rs": {k: shapely.from_wkb(w) for k, w in hotpost.outlines(lab, reg)}}
    a.out.mkdir(parents=True, exist_ok=True)
    for n, b in enumerate(worst, 1):
        b["label"] = f"W{n}  chip {b['chip']} #{b['id']}  IoU {b['iou']}  {b['area_px']:.0f} px"
    for n, b in enumerate(largest, 1):
        b["label"] = f"L{n}  chip {b['chip']} #{b['id']}  IoU {b['iou']}  diff {b['diff_px']:.0f} px"
    for n, m in enumerate(picked, 1):
        m["label"] = f"M{n}  chip {m['chip']}  {m['kind']}"
    sheet(worst, chips, a.out / "worst_iou.png", f"The {len(worst)} lowest IoU, Rust vs Python")
    sheet(largest, chips, a.out / "largest.png", f"The {len(largest)} largest areas of difference")
    sheet(picked, chips, a.out / "merges.png", f"Component changes: Rust joins {len(merges)}, Python joins {len(splits)} (a sample)")
    ious = np.array([b["iou"] for b in buildings])
    summary = {"buildings": len(buildings), "iou_mean": round(float(ious.mean()), 4), "iou_lt_0.6": int((ious < 0.6).sum()),
               "rust_joins": len(merges), "python_joins": len(splits), "worst": worst, "largest": largest, "components": picked}
    (a.out / "cases.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}))


if __name__ == "__main__":
    main()
