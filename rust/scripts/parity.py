"""Parity of a Rust runner (native bench or the wasm in Node) against the repo's Python, streamed (nothing big on disk).

  uv run python rust/scripts/parity.py TOL CMD...     e.g. TOL=0 target/release/bench MAPS 0 stream
Per chip: instance maps identical? (else identical up to relabelling? pixel agreement after the best id matching);
polygons: tol 0 -> against rasterio.features.shapes on the same labels (per id IoU, exact equality);
          tol>0 -> against regular.outlines (the full regularised Python) per id IoU, for information.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
import shapely
from rasterio.features import shapes
from shapely.geometry import shape

from inference.postprocess_vector import Settings
from predictions import regular
from predictions.models.watersheds import Vector

DATA = Path(os.environ.get("HOT_WEB_DATA", ROOT / "outputs/browser_poc/data"))
tol = float(sys.argv[1])
cmd = sys.argv[2:]
REG = tol > 0 or os.environ.get("REF") == "regular"
invalid = 0
overlap_area = area_change = px_area = 0.0
ws = Vector(Settings.from_pairs([f"{k}={v}" for k, v in json.loads((DATA / "settings.json").read_text()).items()]))
maps = np.load(DATA / "maps/torch.npy", mmap_mode="r")
p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
H = W = 512
same, same_relab, agree, ious, exact, missing, extra, nref, py_ms, rs_ms = 0, 0, [], [], 0, 0, 0, 0, [], []
n = 0
while True:
    b = p.stdout.read(4)
    if len(b) < 4:
        break
    js = json.loads(p.stdout.read(int.from_bytes(b, "little")))
    lab = np.frombuffer(p.stdout.read(H * W * 4), np.int32).reshape(H, W)
    i = js["i"]
    t = time.perf_counter()
    ref = ws.instances(np.asarray(maps[i]).astype(np.float32) / 255)
    py_ms.append((time.perf_counter() - t) * 1e3)
    rs_ms.append(js["instances_ms"])
    if np.array_equal(lab, ref):
        same += 1
        agree.append(1.0)
    else:
        # up to relabelling: a one-to-one id mapping
        pairs = np.unique(np.stack([ref.ravel(), lab.ravel()]), axis=1)
        bij = len(pairs[0]) == len(np.unique(pairs[0])) == len(np.unique(pairs[1]))
        same_relab += bij
        # pixel agreement after matching each ref id to its most overlapping id
        m = {}
        for a in np.unique(ref):
            v, c = np.unique(lab[ref == a], return_counts=True)
            m[a] = v[np.argmax(c)]
        agree.append(float((np.vectorize(m.get)(ref) == lab).mean()))
        print(f"chip {i}: differs, bijective relabel {bij}, agreement {agree[-1]:.6f}", flush=True)
    got = {f["properties"]["id"]: shape(f["geometry"]) for f in json.loads(json.dumps(js["geojson"]))["features"]}
    invalid += sum(not g.is_valid for g in got.values())
    got = {k: shapely.make_valid(g) for k, g in got.items()}
    if not REG:
        found = {}
        for g, v in shapes(lab, mask=lab > 0):
            found.setdefault(int(v), []).append(shape(g))
        want = {k: shapely.union_all(v) for k, v in found.items()}
    else:
        want = {k: shapely.set_precision(g, 1e-3) for k, g in regular.outlines(lab, regular.DEFAULT).items()}
        want = {k: g for k, g in want.items() if not g.is_empty}
    nref += len(want)
    missing += len(want.keys() - got.keys())
    extra += len(got.keys() - want.keys())
    for k in want.keys() & got.keys():
        a, g = want[k], got[k]
        u = a.union(g).area
        ious.append(a.intersection(g).area / u if u else 1.0)
        exact += bool(shapely.equals(shapely.normalize(a), shapely.normalize(g)))
    if tol > 0 and got:
        # a coverage: the simplified polygons must not overlap, and cover the same total area as the pixels
        gs = list(got.values())
        u = shapely.union_all(gs)
        overlap_area += sum(g.area for g in gs) - u.area
        area_change += abs(u.area - float((lab > 0).sum()))
        px_area += float((lab > 0).sum())
    n += 1
p.wait()
ious = np.array(ious)
out = {"chips": n, "instance_maps_identical": same, "identical_up_to_relabelling_extra": same_relab, "pixel_agreement_mean": float(np.mean(agree)),
       "pixel_agreement_min": float(np.min(agree)), "polygon_reference": "rasterio.features.shapes" if not REG else "regular.outlines",
       "tolerance": tol, "overlap_area_px": overlap_area, "union_area_change_share": area_change / px_area if px_area else 0.0, "invalid_runner_polygons": invalid, "reference_polygons": nref, "missing": missing, "extra": extra, "polygons_exactly_equal": exact,
       "polygon_iou_mean": float(ious.mean()), "polygon_iou_min": float(ious.min()), "share_iou_ge_0.999": float((ious >= 0.999).mean()),
       "share_iou_ge_0.99": float((ious >= 0.99).mean()), "share_iou_ge_0.9": float((ious >= 0.9).mean()),
       "python_instances_ms_median_during_parity": float(np.median(py_ms)), "runner_instances_ms_median_during_parity": float(np.median(rs_ms))}
print(json.dumps(out, indent=1))
