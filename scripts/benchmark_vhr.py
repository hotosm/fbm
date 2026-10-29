"""Score a by-dataset model on nilsho01/vhr-buildings-benchmark-v1 (400 hand-reviewed chips), as in the benchmark.json files of
LundAISociety/dinov3-building-segmenter-by-dataset.

The benchmark masks are binary, so ground-truth instances are the 8-connected components of the mask. component_pq matches the
8-connected components of the predicted footprint, strict_pq the predicted instances, both at IoU above 0.5, pooled over the chips;
pixel metrics are pooled as well. Predictions are scored at 512 px against the mask upsampled by nearest neighbour. Each run scores
the model twice: with the settings of its postprocess.json and with the defaults of postprocess_vector; a local --weights with a metrics.json next to
it is also scored with its own run's validation-tuned settings (panoptic_tuned).

Usage: uv run python scripts/benchmark_vhr.py <folder in the model repo, e.g. v0.4> [--out benchmark.json] [--revision <model repo rev>] [--encoder vitl16]
       [--weights outputs/runpod/<run>/out/dinov3_decoder_best.pt]  (a local decoder, its config.json next to it; the folder then only gives postprocess.json)
"""

import argparse
import io
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # the stub's tqdm_class parameter is partly unknown
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from inference.postprocess_vector import DEFAULT, Settings, instance_map
from predictions.models._common import fetch
from predictions.models.by_dataset import ByDataset

BENCH, BENCH_REV = "nilsho01/vhr-buildings-benchmark-v1", "55447ee5"
MODELS = "LundAISociety/dinov3-building-segmenter-by-dataset"
GRID = 512
EIGHT = np.ones((3, 3), int)

Labels = NDArray[np.int32] | NDArray[np.intp]  # int32 from scipy, intp from np.unique; 0 = background, 1..n the instances
Row = dict[str, float]  # one chip's counts, keyed as "px_tp", "strict_fp", ...


class Blob(TypedDict):
    bytes: bytes


class Chip(TypedDict):
    """The columns of a benchmark parquet row that are used here."""

    image: Blob
    mask: Blob
    num_buildings: int
    band: str | None
    region: str | None
    mask_source: str | None


class Summary(TypedDict):
    chips: int
    pixel_iou: float
    pixel_f1: float
    pixel_precision: float
    pixel_recall: float
    component_pq_sq_rq: list[float]  # PQ, SQ, RQ
    strict_pq_sq_rq: list[float]
    pred_instances: int
    pred_components: int
    gt_components: int
    stated_buildings: int
    chips_with_any_prediction: int


class Benchmark(TypedDict, total=False):
    benchmark: str
    revision: str
    model: str
    chips: int
    protocol: str
    thresholds: str
    results: dict[str, Summary]
    results_default_settings: dict[str, Summary]
    run_thresholds: dict[str, float]
    results_run_settings: dict[str, Summary]


def label8(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """The 8-connected components of a mask: their label map and count."""
    return ndimage.label(mask, EIGHT)


def match(gt: Labels, pred: Labels) -> tuple[int, int, int, float]:
    """TP, FP, FN and the summed IoU of the matched pairs (IoU > 0.5, so each match is unique) of two label maps."""
    n_gt, n_pred = int(gt.max()), int(pred.max())
    if n_gt == 0 or n_pred == 0:
        return 0, n_pred, n_gt, 0.0
    inter = np.bincount(gt.ravel() * (n_pred + 1) + pred.ravel(), minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)
    area_gt, area_pred = inter.sum(1), inter.sum(0)
    i = inter[1:, 1:]
    iou = i / (area_gt[1:, None] + area_pred[None, 1:] - i)
    hit = iou > 0.5
    tp = int(hit.sum())
    return tp, n_pred - tp, n_gt - tp, float(iou[hit].sum())


def summary(rows: list[Row]) -> Summary:
    s: defaultdict[str, float] = defaultdict(float)
    for r in rows:
        for k, v in r.items():
            s[k] += v
    pq_: Callable[[str], list[float]] = lambda p: [round(x, 4) for x in ((s[f"{p}_iou"] / (s[f"{p}_tp"] + 0.5 * s[f"{p}_fp"] + 0.5 * s[f"{p}_fn"]) if s[f"{p}_tp"] + s[f"{p}_fp"] + s[f"{p}_fn"] else 0.0),
                                           (s[f"{p}_iou"] / s[f"{p}_tp"] if s[f"{p}_tp"] else 0.0),
                                           (s[f"{p}_tp"] / (s[f"{p}_tp"] + 0.5 * s[f"{p}_fp"] + 0.5 * s[f"{p}_fn"]) if s[f"{p}_tp"] + s[f"{p}_fp"] + s[f"{p}_fn"] else 0.0))]
    tp, fp, fn = s["px_tp"], s["px_fp"], s["px_fn"]
    return {
        "chips": len(rows),
        "pixel_iou": round(tp / (tp + fp + fn), 4) if tp + fp + fn else 0.0,
        "pixel_f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else 0.0,
        "pixel_precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "pixel_recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "component_pq_sq_rq": pq_("comp"),
        "strict_pq_sq_rq": pq_("strict"),
        "pred_instances": int(s["pred_instances"]),
        "pred_components": int(s["pred_components"]),
        "gt_components": int(s["gt_components"]),
        "stated_buildings": int(s["stated"]),
        "chips_with_any_prediction": int(s["any"]),
    }


def score(chips: list[Chip], gts: list[Labels], maps: list[NDArray[np.uint8]], flow: Settings) -> dict[str, Summary]:
    rows: list[Row] = []
    groups: defaultdict[str, list[Row]] = defaultdict(list)
    for chip, gt, m in zip(chips, gts, maps, strict=True):
        p = m.astype(np.float32) / 255
        labels = instance_map(p[0], p[1], p[2:4], flow)
        comp, n_comp = label8(labels > 0)
        g, p = gt > 0, labels > 0
        r = {"px_tp": float((g & p).sum()), "px_fp": float((~g & p).sum()), "px_fn": float((g & ~p).sum()),
             "pred_instances": len(np.unique(labels)) - 1, "pred_components": n_comp, "gt_components": int(gt.max()),
             "stated": chip["num_buildings"], "any": float(p.any())}
        for name, pred in (("comp", comp), ("strict", np.unique(labels, return_inverse=True)[1].reshape(labels.shape))):
            tp, fp, fn, iou = match(gt, pred)
            r |= {f"{name}_tp": tp, f"{name}_fp": fp, f"{name}_fn": fn, f"{name}_iou": iou}
        rows.append(r)
        groups["all"].append(r)
        for key in ("band", "region", "mask_source"):
            groups[f"{key}={chip[key] or ('unbanded' if key == 'band' else 'unknown')}"].append(r)
    return {k: summary(v) for k, v in sorted(groups.items(), key=lambda kv: (kv[0] != "all", kv[0]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="folder of the model repo, e.g. v0.4")
    parser.add_argument("--revision", default=None, help="revision of the model repo (default main)")
    parser.add_argument("--out", type=Path, help="where to write the benchmark.json (default: print only)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--weights", type=Path, help="a local decoder (e.g. a run's out/dinov3_decoder_best.pt) instead of the folder's; the folder's postprocess.json is still used")
    parser.add_argument("--encoder", choices=("vits16", "vitl16"), default="vits16", help="the frozen DINOv3 of the model (train-hot --encoder)")
    args = parser.parse_args()

    rev = f"@{args.revision}" if args.revision else ""
    pp = json.loads(Path(hf_hub_download(MODELS, f"{args.folder}/postprocess.json", revision=args.revision)).read_text())
    tuned = Settings.from_pairs([f"{k}={v}" for k, v in pp["settings_used"].items()])
    model = ByDataset(fetch(str(args.weights) if args.weights else f"hub:{MODELS}/{args.folder}/dinov3_decoder.pt{rev}"), tuned, args.encoder)
    model.load()

    table: list[Chip] = pq.read_table(hf_hub_download(BENCH, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=BENCH_REV)).to_pylist()
    images = np.stack([np.array(Image.open(io.BytesIO(c["image"]["bytes"])).convert("RGB")) for c in table])
    gts: list[Labels] = []
    for c in table:
        mask = np.array(Image.open(io.BytesIO(c["mask"]["bytes"])).convert("L")) > 127
        mask = mask.repeat(GRID // mask.shape[0], 0).repeat(GRID // mask.shape[1], 1)  # nearest neighbour
        gts.append(label8(mask)[0])
    maps: list[NDArray[np.uint8]] = []
    for i in range(0, len(images), args.batch):
        maps.extend(model.predict(images[i : i + args.batch]).work)
        print(f"predicted {min(i + args.batch, len(images))}/{len(images)}", flush=True)

    out: Benchmark = {
        "benchmark": BENCH,
        "revision": BENCH_REV,
        "model": str(args.weights) if args.weights else f"{MODELS}/{args.folder} ({model.weights.revision[:8]})",
        "chips": len(table),
        "protocol": "The benchmark masks are binary, so ground-truth instances are the 8-connected components of the mask (touching buildings merge, so dense chips are undercounted). component_pq matches connected components of the predicted footprint, strict_pq matches the predicted instances, both at IoU above 0.5; pixel metrics are pooled over chips; predictions are scored at 512 px against the mask upsampled by nearest neighbour. No test-time augmentation.",
        "thresholds": f"the settings of {args.folder}/postprocess.json (found by the training run's sweep on its validation tiles; nothing was tuned on the benchmark): {pp['settings_used']}",
        "results": score(table, gts, maps, tuned),
        "results_default_settings": score(table, gts, maps, DEFAULT),
    }
    run_metrics = args.weights.with_name("metrics.json") if args.weights else None
    if run_metrics and run_metrics.exists() and "panoptic_tuned" in (m := json.loads(run_metrics.read_text())):
        own = m["panoptic_tuned"]["thresholds"]
        out["run_thresholds"] = own
        out["results_run_settings"] = score(table, gts, maps, Settings.from_pairs([f"{k}={v}" for k, v in own.items()]))
    a, d = out["results"]["all"], out["results_default_settings"]["all"]
    print(f"{args.folder}: pixel F1 {a['pixel_f1']} IoU {a['pixel_iou']}  component PQ {a['component_pq_sq_rq'][0]}  strict PQ {a['strict_pq_sq_rq'][0]} (defaults {d['strict_pq_sq_rq'][0]})  "
          f"found/stated {a['pred_instances'] / a['stated_buildings']:.0%}  empty chips with a detection {out['results']['band=empty']['chips_with_any_prediction']}/100")
    if "results_run_settings" in out and "run_thresholds" in out:
        print(f"  strict PQ with the run's own tuned settings {out['run_thresholds']}: {out['results_run_settings']['all']['strict_pq_sq_rq'][0]}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
