"""Server-side reference for the browser POC, on the 400 chips of nilsho01/vhr-buildings-benchmark-v1.

  chips     writes the chips as PNG and the ground-truth instance maps (as scripts/benchmark_vhr.py builds them) to DATA
  torch     ByDataset.predict as the pipeline runs it (PyTorch, bf16 autocast) -> DATA/maps/torch.npy
  ort NAME  an ONNX variant with onnxruntime CPU -> DATA/maps/NAME.npy, and its time per chip
  score     every DATA/maps/*.npy: instances with the model's tuned settings, then polygons (geo.vectorise, regularised as make-predictions does)
            rasterised back; strict/component PQ and pixel F1 against the ground truth, and the agreement with torch.npy
  score-rust  the Rust/wasm postprocessing (the repo's rust/run_node.mjs, Node) on torch.npy: its polygons, simplified (tolerance 1)
            and exact (tolerance 0), rasterised back and scored like `score` -> scores.json "rust-tol1", "rust-tol0"
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

FOLDER = "v0.4.1-lr-wide"
MODELS = "LundAISociety/dinov3-building-segmenter-by-dataset"


def chips(data: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from scipy import ndimage

    from benchmark_vhr import BENCH, BENCH_REV, EIGHT, GRID

    table = pq.read_table(hf_hub_download(BENCH, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=BENCH_REV)).to_pylist()
    (data / "chips").mkdir(parents=True, exist_ok=True)
    gts, meta = [], []
    for i, c in enumerate(table):
        Image.open(io.BytesIO(c["image"]["bytes"])).convert("RGB").save(data / "chips" / f"{i:03d}.png")
        mask = np.array(Image.open(io.BytesIO(c["mask"]["bytes"])).convert("L")) > 127
        mask = mask.repeat(GRID // mask.shape[0], 0).repeat(GRID // mask.shape[1], 1)
        gts.append(ndimage.label(mask, EIGHT)[0].astype(np.int32))
        meta.append({k: c[k] for k in ("tile_id", "band", "region", "mask_source", "num_buildings")})
    np.save(data / "gt.npy", np.stack(gts))
    (data / "meta.json").write_text(json.dumps(meta))
    print(f"{len(table)} chips")


def images(data: Path) -> np.ndarray:
    from PIL import Image

    return np.stack([np.array(Image.open(p)) for p in sorted((data / "chips").glob("*.png"))])


def run_torch(data: Path) -> None:
    from predictions.models._common import fetch
    from predictions.models.by_dataset import ByDataset
    from predictions.models.watersheds import Vector

    model = ByDataset(fetch(f"hub:{MODELS}/{FOLDER}/dinov3_decoder.pt"), Vector())
    model.load()
    imgs, out = images(data), []
    model.predict(imgs[:1])
    t = time.perf_counter()
    for i in range(0, len(imgs), 16):
        out.extend(model.predict(imgs[i : i + 16]).work)
    dt = time.perf_counter() - t
    (data / "maps").mkdir(exist_ok=True)
    np.save(data / "maps" / "torch.npy", np.stack(out))
    print(f"torch on {model.device}: {dt / len(imgs) * 1000:.0f} ms/chip (batch 16)")
    _timing(data, "torch", {"device": str(model.device), "ms_per_chip": dt / len(imgs) * 1000, "batch": 16})


def run_ort(data: Path, name: str, threads: int) -> None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    s = ort.InferenceSession(str(ROOT / "map-inspector/onnx" / f"model_{name}.onnx"), opts, providers=["CPUExecutionProvider"])
    imgs, out, times = images(data), [], []
    s.run(None, {"image": imgs[:1]})
    for im in imgs:
        t = time.perf_counter()
        out.append(s.run(None, {"image": im[None]})[0][0])
        times.append(time.perf_counter() - t)
    (data / "maps").mkdir(exist_ok=True)
    np.save(data / "maps" / f"ort-{name}.npy", np.stack(out))
    print(f"ort {name} ({threads} threads): {np.median(times) * 1000:.0f} ms/chip median")
    _timing(data, f"ort-{name}", {"device": f"cpu, {threads} threads", "ms_per_chip": float(np.median(times) * 1000), "batch": 1})


def _timing(data: Path, key: str, value: dict) -> None:
    f = data / "timing.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[key] = value
    f.write_text(json.dumps(d, indent=1))


def polygons_back(labels: np.ndarray) -> tuple[np.ndarray, list]:
    """make-predictions' polygons of a label map (regularised), in pixel coordinates, burnt back onto the grid as instance ids."""
    import shapely
    from rasterio.features import rasterize

    from predictions import regular

    outl = regular.outlines(labels, regular.DEFAULT)
    geoms = []
    for k, g in outl.items():
        g = shapely.set_precision(g, 1e-3)
        if not g.is_empty:
            geoms.append((g, k))
    burnt = rasterize(geoms, out_shape=labels.shape, fill=0, dtype="int32") if geoms else np.zeros(labels.shape, np.int32)
    return burnt, geoms


def _row(gt: np.ndarray, lab: np.ndarray, meta: dict) -> dict:
    """one chip's counts for benchmark_vhr.summary: pixels, and component and strict instance matches against the ground truth."""
    from benchmark_vhr import EIGHT, match
    from scipy import ndimage

    comp, n_comp = ndimage.label(lab > 0, EIGHT)
    g, p = gt > 0, lab > 0
    r = {"px_tp": float((g & p).sum()), "px_fp": float((~g & p).sum()), "px_fn": float((g & ~p).sum()),
         "pred_instances": len(np.unique(lab)) - 1, "pred_components": n_comp, "gt_components": int(gt.max()),
         "stated": meta["num_buildings"], "any": float(p.any())}
    for name, pred in (("comp", comp), ("strict", np.unique(lab, return_inverse=True)[1].reshape(lab.shape))):
        tp, fp, fn, iou = match(gt, pred)
        r |= {f"{name}_tp": tp, f"{name}_fp": fp, f"{name}_fn": fn, f"{name}_iou": iou}
    return r


def score_rust(data: Path) -> None:
    import subprocess

    import shapely
    from rasterio.features import rasterize

    from benchmark_vhr import summary

    gts = np.load(data / "gt.npy")
    meta = json.loads((data / "meta.json").read_text())
    rust = Path(__file__).resolve().parents[2] / "rust"
    results = json.loads((data / "scores.json").read_text()) if (data / "scores.json").exists() else {}
    for tol in (1, 0):
        proc = subprocess.Popen(["node", "run_node.mjs", str(data / "maps" / "torch.npy"), str(tol), "stream"], cwd=rust, stdout=subprocess.PIPE)
        rows: dict[str, list] = {"instances": [], "polygons": []}
        ms: dict[str, list] = {"instances": [], "polygons": []}
        for i, gt in enumerate(gts):
            n = int.from_bytes(proc.stdout.read(4), "little")
            head = json.loads(proc.stdout.read(n))
            labels = np.frombuffer(proc.stdout.read(gt.size * 4), np.int32).reshape(gt.shape)
            geoms = [(shapely.geometry.shape(f["geometry"]), f["properties"]["id"]) for f in head["geojson"]["features"]]
            burnt = rasterize(geoms, out_shape=gt.shape, fill=0, dtype="int32") if geoms else np.zeros(gt.shape, np.int32)
            rows["instances"].append(_row(gt, labels, meta[i]))
            rows["polygons"].append(_row(gt, burnt, meta[i]))
            ms["instances"].append(head["instances_ms"])
            ms["polygons"].append(head["polygons_ms"])
        proc.wait()
        name = f"rust-tol{tol}"
        results[name] = {"instances": summary(rows["instances"]), "polygons": summary(rows["polygons"]),
                         "node_wasm_ms_per_chip_median": {k: float(np.median(v)) for k, v in ms.items()}}
        a, p = results[name]["instances"], results[name]["polygons"]
        print(f"{name:10s} strict PQ {a['strict_pq_sq_rq'][0]:.4f} (polygons {p['strict_pq_sq_rq'][0]:.4f})  F1 {a['pixel_f1']:.4f} "
              f"(polygons {p['pixel_f1']:.4f})", flush=True)
        (data / "scores.json").write_text(json.dumps(results, indent=1))


def score_all(data: Path, only: list[str]) -> None:
    from inference.postprocess_vector import Settings
    from predictions.models.watersheds import Vector

    from benchmark_vhr import summary

    pp = json.loads(Path(__import__("huggingface_hub").hf_hub_download(MODELS, f"{FOLDER}/postprocess.json")).read_text())
    ws = Vector(Settings.from_pairs([f"{k}={v}" for k, v in pp["settings_used"].items()]))
    gts = np.load(data / "gt.npy")
    meta = json.loads((data / "meta.json").read_text())
    ref = np.load(data / "maps" / "torch.npy", mmap_mode="r")
    results = json.loads((data / "scores.json").read_text()) if (data / "scores.json").exists() else {}
    for f in sorted((data / "maps").glob("*.npy")):
        if only and f.stem not in only:
            continue
        maps = np.load(f, mmap_mode="r")
        rows = {"instances": [], "polygons": []}
        t_inst = t_poly = 0.0
        for i, (gt, m) in enumerate(zip(gts, maps, strict=True)):
            t = time.perf_counter()
            labels = ws.instances(np.asarray(m).astype(np.float32) / 255)
            t_inst += time.perf_counter() - t
            t = time.perf_counter()
            burnt, _ = polygons_back(labels)
            t_poly += time.perf_counter() - t
            for kind, lab in (("instances", labels), ("polygons", burnt)):
                rows[kind].append(_row(gt, lab, meta[i]))
        diff = np.abs(np.asarray(maps).astype(np.int16) - np.asarray(ref).astype(np.int16))
        results[f.stem] = {
            "instances": summary(rows["instances"]),
            "polygons": summary(rows["polygons"]),
            "maps_vs_torch": {"max_abs": int(diff.max()), "mean_abs": float(diff.mean()), "share_px_off_by_more_than_2": float((diff > 2).mean())},
            "python_postprocess_ms_per_chip": {"instances": t_inst / len(gts) * 1000, "polygons": t_poly / len(gts) * 1000},
        }
        a, p = results[f.stem]["instances"], results[f.stem]["polygons"]
        print(f"{f.stem:18s} strict PQ {a['strict_pq_sq_rq'][0]:.4f} (polygons {p['strict_pq_sq_rq'][0]:.4f})  F1 {a['pixel_f1']:.4f} (polygons {p['pixel_f1']:.4f})  "
              f"maps vs torch mean |d| {diff.mean():.3f}  py postprocess {t_inst / len(gts) * 1000:.0f}+{t_poly / len(gts) * 1000:.0f} ms/chip", flush=True)
        (data / "scores.json").write_text(json.dumps(results, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chips", "torch", "ort", "score", "score-rust"))
    ap.add_argument("name", nargs="*")
    ap.add_argument("--data", type=Path, default=ROOT / "outputs/browser_poc/data")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    a.data = a.data.resolve()  # score-rust runs Node in rust/
    a.data.mkdir(parents=True, exist_ok=True)
    if a.cmd == "chips":
        chips(a.data)
    elif a.cmd == "torch":
        run_torch(a.data)
    elif a.cmd == "ort":
        for n in a.name:
            run_ort(a.data, n, a.threads)
    elif a.cmd == "score-rust":
        score_rust(a.data)
    else:
        score_all(a.data, a.name)


if __name__ == "__main__":
    main()
