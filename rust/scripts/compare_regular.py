"""The Rust postprocessing (hotpost) against the Python (postprocess_vector.instance_map + predictions.regular + geo.vectorise) on the 400
benchmark chips of map-inspector/bench/reference.py (DATA/maps/torch.npy, gt.npy, meta.json).

    uv run python rust/scripts/compare_regular.py [--data DATA] [--n N]

Per chip: whether the instance maps are identical; per building, the IoU of the Rust regular outline with the Python one; both sets of
outlines burnt back and scored against the ground truth (strict and component PQ, pixel F1, as reference.py `score`); whether the lon/lat
polygons hotpost.vectorise_maps writes are valid; the time of each. -> rust/results/regular_vs_python.json
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import shapely
from rasterio.features import rasterize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hotpost_py import hotpost
from benchmark_vhr import summary

from inference import postprocess_vector
from predictions import geo, regular

sys.path.insert(0, str(ROOT / "map-inspector" / "bench"))
from reference import FOLDER, MODELS, _row

DATA = ROOT.parent / "dataset-hot" / "outputs" / "browser_poc" / "data"


def burn(geoms: dict[int, shapely.Geometry], shape: tuple[int, int]) -> np.ndarray:
    items = [(g, k) for k, g in geoms.items() if not g.is_empty]
    return (
        rasterize(items, out_shape=shape, fill=0, dtype="int32")
        if items
        else np.zeros(shape, np.int32)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--n", type=int, default=0, help="only the first N chips")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download

    pp = json.loads(
        Path(hf_hub_download(MODELS, f"{FOLDER}/postprocess.json")).read_text()
    )
    flow = postprocess_vector.Settings.from_pairs(
        [f"{k}={v}" for k, v in pp["settings_used"].items()]
    )
    maps = np.load(a.data / "maps" / "torch.npy", mmap_mode="r")
    gts = np.load(a.data / "gt.npy", mmap_mode="r")
    meta = json.loads((a.data / "meta.json").read_text())
    n = min(a.n or len(maps), len(maps))
    reg = regular.DEFAULT.describe()
    rows = {"instances": [], "python": [], "rust": []}
    ious, missing, extra, same_labels, invalid, polys = [], 0, 0, 0, 0, 0
    t = {
        "py_instances": 0.0,
        "rs_instances": 0.0,
        "py_outlines": 0.0,
        "rs_outlines": 0.0,
        "py_vectorise": 0.0,
        "rs_vectorise": 0.0,
    }
    for i in range(n):
        m = np.ascontiguousarray(maps[i])
        p = m.astype(np.float32) / 255
        t0 = time.perf_counter()
        lab_py = postprocess_vector.instance_map(p[0], p[1], p[2:4], flow)
        t1 = time.perf_counter()
        lab = hotpost.instance_map(m, asdict(flow))
        t2 = time.perf_counter()
        t["py_instances"] += t1 - t0
        t["rs_instances"] += t2 - t1
        same_labels += bool(np.array_equal(lab, lab_py))
        t0 = time.perf_counter()
        py = {
            k: shapely.set_precision(g, 1e-3)
            for k, g in regular.outlines(lab, regular.DEFAULT).items()
        }
        t1 = time.perf_counter()
        rs = {k: shapely.from_wkb(w) for k, w in hotpost.outlines(lab, reg)}
        t2 = time.perf_counter()
        t["py_outlines"] += t1 - t0
        t["rs_outlines"] += t2 - t1
        for k in py.keys() | rs.keys():
            if k not in rs:
                missing += 1
            elif k not in py:
                extra += 1
            else:
                u = shapely.union(py[k], rs[k]).area
                ious.append(
                    shapely.intersection(py[k], rs[k]).area / u if u > 0 else 1.0
                )
        rows["instances"].append(_row(gts[i], lab, meta[i]))
        rows["python"].append(_row(gts[i], burn(py, lab.shape), meta[i]))
        rows["rust"].append(_row(gts[i], burn(rs, lab.shape), meta[i]))
        # the whole step as the pipeline runs it: maps -> lon/lat WKB
        t0 = time.perf_counter()
        geo.vectorise(lab, p[0], 0, 0, 1.0, regularise=regular.DEFAULT)
        t1 = time.perf_counter()
        found, _, _ = hotpost.vectorise_maps(m, 0, 0, 19, asdict(flow), reg)
        t2 = time.perf_counter()
        t["py_vectorise"] += t1 - t0
        t["rs_vectorise"] += t2 - t1
        geoms = shapely.from_wkb([w for _, w, _, _ in found])
        polys += len(geoms)
        invalid += int((~shapely.is_valid(geoms)).sum()) if len(geoms) else 0
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n}", flush=True)
    ious = np.array(ious)
    out = {
        "chips": n,
        "instance_maps_identical": same_labels,
        "buildings_python": len(ious) + missing,
        "buildings_rust": len(ious) + extra,
        "missing_in_rust": missing,
        "extra_in_rust": extra,
        "iou": {
            "mean": round(float(ious.mean()), 4),
            "median": round(float(np.median(ious)), 4),
            "p10": round(float(np.quantile(ious, 0.1)), 4),
            "share_ge_0.9": round(float((ious >= 0.9).mean()), 4),
            "share_ge_0.95": round(float((ious >= 0.95).mean()), 4),
            "min": round(float(ious.min()), 4),
        },
        "rust_lonlat_polygons": polys,
        "rust_lonlat_invalid": invalid,
        "scores": {k: summary(v) for k, v in rows.items()},
        "ms_per_chip": {k: round(v / n * 1000, 1) for k, v in t.items()},
    }
    out["ms_per_chip"]["py_vectorise"] = round(
        (t["py_vectorise"] + t["py_instances"]) / n * 1000, 1
    )  # instances + polygons, as the pipeline
    (ROOT / "rust" / "results").mkdir(exist_ok=True)
    (ROOT / "rust" / "results" / "regular_vs_python.json").write_text(
        json.dumps(out, indent=1)
    )
    s = out["scores"]
    print(json.dumps({k: v for k, v in out.items() if k != "scores"}, indent=1))
    for k in ("instances", "python", "rust"):
        print(
            f"{k:10s} strict PQ {s[k]['strict_pq_sq_rq'][0]:.4f}  component PQ {s[k]['component_pq_sq_rq'][0]:.4f}  pixel F1 {s[k]['pixel_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
