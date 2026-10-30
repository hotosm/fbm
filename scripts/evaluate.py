"""Test the detectors on a dataset that is under control: tiles where the labels and the models agree, with one problem put in at a time.

    uv run python scripts/evaluate.py --dataset build/v1.1 --kind ghost --kind hallucination --out build/audit/eval.json

For each project, tiles are read at random and only the clean ones are kept: every label is matched by the buildings of at least three of
the models and every building of every model is covered by the labels (a clean tile can still have a problem, but a rare one). Then
`inject.corrupt` puts one problem into a copy of each, and all the detectors run on the copy and on the clean original (the control).

For each kind of problem the report has, as a function of the raw score an issue must reach (the detectors' own, before `calibrate.py`):
  recall      the share of the corrupted tiles where an issue of that kind overlaps the region of the problem
  false       issues of that kind on the control tiles, per 100 tiles (the labels there are clean, so these are the false alarms)
  auc         how often a corrupted tile ranks above a control tile by its most confident issue of that kind
and per project the recall at confidence 0.3, since the dataset is not the same in every project. `confusion` says how often a detector
of another kind fires on the problem of a kind (a cut label looks like a merged one to a detector that sees only the shape).
"""

# pyright: basic
import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from cache_masks import CachedMasks
from inject import Injection, corrupt
from shapely.geometry.base import BaseGeometry

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import (
    A_MIN,
    KINDS,
    MODELS,
    AuditTile,
    Issue,
    Predictions,
    iou,
    load_tiles,
    project_rows,
    union,
)
from pipeline.steps.audit.run import detectors

THRESHOLDS = (0.1, 0.3, 0.5, 0.7)
MATCH = 0.4  # the share of the smaller of an issue's area and the region of the problem that they must share


BASES = {
    "clean": (0.6, 3, 0.6),
    "loose": (0.4, 2, 0.4),
}  # IoU a label needs, with how many models, and the share of a building that the labels cover


def is_clean(tile: AuditTile, base: str = "clean") -> bool:
    level, models, covers = BASES[base]
    labels = [s for s in tile.labels if s.area >= A_MIN and not s.clipped]
    if len(labels) < 3:
        return False
    for label in labels:
        if sum(max((iou(label.geometry, p.geometry) for p in model), default=0.0) >= level for model in tile.models) < models:
            return False
    covered = union(tile.labels)
    return all(
        p.area < A_MIN or p.clipped or p.geometry.intersection(covered).area / p.area >= covers for model in tile.models for p in model
    )


def hit(issue: Issue, region: BaseGeometry) -> bool:
    inter = issue.area.intersection(region).area
    return inter > 0 and inter / min(issue.area.area, region.area) >= MATCH


def best(issues: list[Issue], kind: str, region: BaseGeometry | None = None) -> float:
    """The confidence of the most confident issue of `kind` (that overlaps `region`, if given); 0 when there is none."""
    return max((i.confidence for i in issues if i.kind == kind and (region is None or hit(i, region))), default=0.0)


def by_severity(severity: list[float], hits: list[float]) -> dict[str, float]:
    """The recall at confidence 0.3 for the third of the problems that is the weakest, the middle third and the strongest (by `severity`)."""
    if len(severity) < 6:
        return {}
    cuts = np.quantile(severity, [1 / 3, 2 / 3])
    bins = np.digitize(severity, cuts)
    names = ["weakest third", "middle third", "strongest third"]
    return {
        f"{names[b]} (up to {cuts[b]:.2f})" if b < 2 else names[b]: float(
            np.mean([h >= 0.3 for h, x in zip(hits, bins, strict=True) if x == b])
        )
        for b in range(3)
    }


def auc(positive: list[float], negative: list[float]) -> float:
    if not positive or not negative:
        return float("nan")
    p, n = np.array(positive)[:, None], np.array(negative)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--kind", action="append", choices=KINDS, help="a problem to test (repeat for several); default: all")
    parser.add_argument("--project", type=int, action="append", help="a project to take tiles from (repeat); default: all with predictions")
    parser.add_argument("--scan", type=int, default=150, help="tiles read at random in each project to find clean ones")
    parser.add_argument("--per-project", type=int, default=15, help="clean tiles used in each project")
    parser.add_argument(
        "--base",
        choices=sorted(BASES),
        default="clean",
        help="how well the labels must agree with the models in the tiles that problems are put into",
    )
    parser.add_argument("--masks", type=Path, help="the building channels kept by cache_masks.py: only the tiles in them are used, with the channels")
    parser.add_argument("--detector", action="append", default=[], help="KIND=MODULE: run this module of pipeline.steps.audit for the kind (repeat)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="write the report here (JSON)")
    args = parser.parse_args()
    kinds = args.kind or list(KINDS)
    rng = np.random.default_rng(args.seed)
    ds = open_dataset(args.dataset)
    models = [Predictions(name) for name in MODELS]
    found = detectors(kinds)  # only these run, so the confusion is among them
    for choice in args.detector:
        kind, module = choice.split("=")
        module, _, function = module.partition(":")
        found[kind] = getattr(importlib.import_module(f"pipeline.steps.audit.{module}"), function or "detect")
    masks = [CachedMasks(args.masks / f"{name}.npz") for name in MODELS if (args.masks / f"{name}.npz").exists()] if args.masks else []

    base: dict[int, list[AuditTile]] = {}
    for project in args.project or sorted(ds.projects):
        rows = project_rows(ds, project)
        if masks:
            keys = ds.keys
            rows = [r for r in rows if (project, keys.column("tile_x")[r].as_py(), keys.column("tile_y")[r].as_py()) in masks[0]]
            if not rows:
                continue
        rows = sorted(int(r) for r in rng.choice(rows, size=min(len(rows), args.scan), replace=False))
        clean = [t for t in load_tiles(ds, models, rows, masks) if is_clean(t, args.base)]
        if clean:
            base[project] = clean[: args.per_project]
    total = sum(len(t) for t in base.values())
    print(f"{total} clean tiles from {len(base)} projects", flush=True)

    control: dict[tuple[int, int, int], list[Issue]] = {}
    for tiles in base.values():
        for tile in tiles:
            control[tile.key] = [i for detect in found.values() for i in detect(tile)]
    report: dict[str, object] = {"tiles": total, "projects": len(base), "kinds": {}}
    confusion: dict[str, dict[str, float]] = {}
    for kind in kinds:
        injected: list[tuple[int, Injection, list[Issue]]] = []
        for project, tiles in base.items():
            for tile in tiles:
                result = corrupt(tile, kind, rng)
                if result is not None:
                    changed, injection = result
                    injected.append((project, injection, [i for detect in found.values() for i in detect(changed)]))
        hits = [best(issues, kind, injection.region) for _, injection, issues in injected]
        controls = [best(issues, kind) for issues in control.values()]
        per_project: dict[int, list[float]] = defaultdict(list)
        for (project, _, _), h in zip(injected, hits, strict=True):
            per_project[project].append(float(h >= 0.3))
        report["kinds"][kind] = {  # type: ignore[index]
            "injected": len(injected),
            "recall": {str(t): float(np.mean([h >= t for h in hits])) for t in THRESHOLDS},
            "false_per_100_tiles": {str(t): float(100 * np.mean([c >= t for c in controls])) for t in THRESHOLDS},
            "auc": auc(hits, controls),
            "recall_by_project_at_0.3": {str(p): float(np.mean(v)) for p, v in sorted(per_project.items())},
            "recall_by_severity_at_0.3": by_severity([float(inj.detail["severity"]) for _, inj, _ in injected], hits),
        }
        confusion[kind] = {
            other: float(np.mean([best(issues, other, injection.region) >= 0.3 for _, injection, issues in injected])) for other in kinds
        }
    report["confusion"] = confusion
    print(
        f"{'kind':14} {'n':>4} "
        + " ".join(f"rec@{t:<4}" for t in THRESHOLDS)
        + "   "
        + " ".join(f"fp@{t:<4}" for t in THRESHOLDS)
        + "   auc"
    )
    for kind in kinds:
        k = report["kinds"][kind]  # type: ignore[index]
        print(
            f"{kind:14} {k['injected']:>4} "
            + " ".join(f"{k['recall'][str(t)]:8.2f}" for t in THRESHOLDS)
            + "   "
            + " ".join(f"{k['false_per_100_tiles'][str(t)]:7.1f}" for t in THRESHOLDS)
            + f"   {k['auc']:.3f}"
        )
    print("\nrecall at confidence 0.3 by how severe the problem is")
    for kind in kinds:
        print(f"{kind:14} " + "   ".join(f"{k} {v:.2f}" for k, v in report["kinds"][kind]["recall_by_severity_at_0.3"].items()))  # type: ignore[index]
    print("\nconfusion (rows: the problem put in, columns: the detector that fires on it at confidence >= 0.3)")
    print(f"{'':14} " + " ".join(f"{k[:7]:>8}" for k in kinds))
    for kind in kinds:
        print(f"{kind:14} " + " ".join(f"{confusion[kind][other]:8.2f}" for other in kinds))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(f"report in {args.out}")


if __name__ == "__main__":
    main()
