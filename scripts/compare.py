"""Score detectors against the reviews of `votes.json`: how well does the raw score tell a real problem from a false alarm?

    uv run python scripts/compare.py --kind ghost --detector ghost --detector ghost_channels

A detector is a module of `pipeline.steps.audit` with a `detect(tile) -> list[Issue]`. Each review is of an issue of the audit; the detector
runs on the review's tile, and the issue of the same kind that overlaps the reviewed outline gives its raw score (0 if there is none). The reviews
are of what the first detectors found, so a detector that finds other things is judged on the ones both find: this is a check against
getting worse on what was reviewed, not a measure of what a detector misses (`evaluate.py` injects errors for that).
Per detector: AUC of the raw score for unreliable (yes or maybe) against false alarm (no), and for a real problem (yes) against the rest;
the share of the reviewed issues it finds at all, and at a raw score of 0.5 how many of the yes and of the no reviews it keeps.
"""

# pyright: basic
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import shapely
from cache_masks import CachedMasks

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import MODELS, Detector, Predictions, load_tiles

VOTES = Path(__file__).with_name("votes.json")
OVERLAP = 0.4  # of the smaller of the two outlines, for an issue to be the reviewed one


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    if not len(positive) or not len(negative):
        return float("nan")
    return float(((positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum()) / (len(positive) * len(negative)))


def scores(detect: Detector, kind: str, votes: list[dict], tiles: dict) -> np.ndarray:
    out = []
    for v in votes:
        region = shapely.from_wkt(v["outline_wkt"])
        issues = detect(tiles[(v["project"], *v["tile"])])
        out.append(max((i.confidence for i in issues if i.kind == kind and i.area.intersection(region).area / min(i.area.area, region.area) >= OVERLAP), default=0.0))
    return np.array(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--kind", required=True)
    parser.add_argument("--masks", type=Path, default=Path("build/audit/masks"), help="the building channels kept by cache_masks.py")
    parser.add_argument("--detector", action="append", required=True, help="a module of pipeline.steps.audit, or module:function (repeat to compare)")
    args = parser.parse_args()
    votes = [v for v in json.loads(VOTES.read_text())["votes"] if v["sharp"] and v["kind"] == args.kind]
    ds = open_dataset(args.dataset)
    models = [Predictions(name) for name in MODELS]
    index = {key: i for i, key in enumerate(zip(*(ds.keys.column(c).to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True))}
    masks = [CachedMasks(args.masks / f"{name}.npz") for name in MODELS if (args.masks / f"{name}.npz").exists()]
    print(f"building channels of {len(masks)} of {len(MODELS)} models")
    tiles = {t.key: t for t in load_tiles(ds, models, sorted({index[(v["project"], *v["tile"])] for v in votes}), masks)}
    votes = [v for v in votes if (v["project"], *v["tile"]) in tiles]
    verdict = np.array([v["verdict"] for v in votes])
    print(f"{args.kind}: {len(votes)} reviews: {dict(zip(*np.unique(verdict, return_counts=True), strict=True))}")
    for name in args.detector:
        module, _, function = name.partition(":")
        raw = scores(getattr(importlib.import_module(f"pipeline.steps.audit.{module}"), function or "detect"), args.kind, votes, tiles)
        yes, no = verdict == "yes", verdict == "no"
        print(
            f"{name:>16}: found {np.mean(raw > 0):4.0%} | AUC unreliable/no {auc(raw[~no], raw[no]):.3f}, yes/rest {auc(raw[yes], raw[~yes]):.3f}"
            f" | at 0.5 keeps {np.mean(raw[yes] >= 0.5):4.0%} of yes, {np.mean(raw[no] >= 0.5):4.0%} of no"
        )


if __name__ == "__main__":
    main()
