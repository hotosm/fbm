"""Browser runs (data/browser/TAG) against the server-side reference.

  maps TAG NAME     stacks the maps a browser run sent back into data/maps/NAME.npy, so `reference.py score NAME` scores them
  post TAG [MAPS]   the Pyodide postprocessing of a run against the native Python on the same maps (data/maps/MAPS.npy, default torch):
                    instance maps identical?, polygons per instance (IoU of the browser's and the native polygon), and the time of both
  times TAG         the timings of a run
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/browser_poc/data"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(Path(__file__).parent)]


def maps(tag: str, name: str) -> None:
    d = DATA / "browser" / tag / "maps"
    n = len(list(d.glob("*.bin")))
    np.save(DATA / "maps" / f"{name}.npy", np.stack([np.fromfile(d / f"{i}.bin", np.uint8).reshape(4, 512, 512) for i in range(n)]))
    print(f"{n} chips -> maps/{name}.npy")


def post(tag: str, source: str) -> None:
    import shapely

    from inference.postprocess_vector import Settings
    from predictions import regular
    from predictions.models.watersheds import Vector

    ws = Vector(Settings.from_pairs([f"{k}={v}" for k, v in json.loads((DATA / "settings.json").read_text()).items()]))
    ref = np.load(DATA / "maps" / f"{source}.npy", mmap_mode="r")
    d = DATA / "browser" / tag
    n = len(list((d / "labels").glob("*.bin")))
    same_labels, ious, missing, extra, total = 0, [], 0, 0, 0
    for i in range(n):
        lab_b = np.fromfile(d / "labels" / f"{i}.bin", np.int32).reshape(512, 512)
        lab_n = ws.instances(np.asarray(ref[i]).astype(np.float32) / 255)
        same_labels += bool(np.array_equal(lab_b, lab_n))
        native = {k: shapely.set_precision(g, 1e-3) for k, g in regular.outlines(lab_n, regular.DEFAULT).items()}
        native = {k: g for k, g in native.items() if not g.is_empty}
        browser = {k: shapely.from_wkb(w) for k, w in json.loads((d / "post" / f"{i}.json").read_text())["wkb"]}
        total += len(native)
        missing += len(native.keys() - browser.keys())
        extra += len(browser.keys() - native.keys())
        for k in native.keys() & browser.keys():
            a, b = native[k], browser[k]
            u = a.union(b).area
            ious.append(a.intersection(b).area / u if u else 1.0)
    ious = np.array(ious)
    out = {"chips": n, "instance_maps_identical": same_labels, "native_polygons": total, "missing_in_browser": missing, "extra_in_browser": extra,
           "polygon_iou_mean": float(ious.mean()), "polygon_iou_min": float(ious.min()), "share_iou_ge_0.999": float((ious >= 0.999).mean()),
           "share_iou_ge_0.99": float((ious >= 0.99).mean())}
    print(json.dumps(out, indent=1))
    (d / "parity.json").write_text(json.dumps(out, indent=1))


def times(tag: str) -> None:
    d = DATA / "browser" / tag
    s = json.loads((d / "summary.json").read_text())
    srv = json.loads((d / "server.json").read_text())
    chips = s.pop("chips")
    out = {k: v for k, v in s.items() if k not in ("userAgent",)} | {"wall_s": srv["wall_s"], "pyodide_download_mb": srv["pyodide_bytes"] / 1e6}
    for k in ("model_ms", "post_ms", "instances_ms", "polygons_ms"):
        v = np.array([c[k] for c in chips if k in c])
        if len(v):
            out[k] = {"first": round(float(v[0])), "median": round(float(np.median(v[1:] if len(v) > 1 else v))), "p90": round(float(np.percentile(v, 90))), "max": round(float(v.max()))}
    print(json.dumps(out, indent=1))
    (d / "times.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("maps", "post", "times"))
    ap.add_argument("tag")
    ap.add_argument("name", nargs="?")
    a = ap.parse_args()
    if a.cmd == "maps":
        maps(a.tag, a.name or a.tag)
    elif a.cmd == "post":
        post(a.tag, a.name or "torch")
    else:
        times(a.tag)


if __name__ == "__main__":
    main()
