"""Fit the confidence to the reviews of `votes.json`, and check it by leaving out one project at a time.

    uv run python scripts/fit_votes.py --dataset build/v1.1

Each review is of an issue of the first audit. The detectors run again on its tile, the issue of the same kind that overlaps the reviewed
outline is its raw score now, and `calibrate.fit` fits the share of unreliable ones (yes or cannot tell, against false alarm) to it. Only the projects with
sharp imagery are used: in the satellite ones nearly every review was cannot tell. Writes `calibration.json`.
"""

# pyright: basic
import argparse
import json
from pathlib import Path

import numpy as np
import shapely

from pipeline.layout import open_dataset
from pipeline.steps.audit import calibrate
from pipeline.steps.audit.common import KINDS, MODELS, Predictions, load_tiles
from pipeline.steps.audit.run import detectors

VOTES = Path(__file__).with_name("votes.json")
OVERLAP = 0.4  # of the smaller of the two outlines, for an issue to be the reviewed one


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    return float(
        ((positive[:, None] > negative[None, :]).sum() + 0.5 * (positive[:, None] == negative[None, :]).sum())
        / (len(positive) * len(negative))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--dry-run", action="store_true", help="print the fit, do not write calibration.json")
    args = parser.parse_args()
    votes = [v for v in json.loads(VOTES.read_text())["votes"] if v["sharp"]]
    ds = open_dataset(args.dataset)
    models = [Predictions(name) for name in MODELS]
    found = detectors(KINDS)
    index = {key: i for i, key in enumerate(zip(*(ds.keys.column(c).to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True))}
    tiles = {t.key: t for t in load_tiles(ds, models, sorted({index[(v["project"], *v["tile"])] for v in votes}))}
    raw, bad, project = [], [], []
    for v in votes:
        region = shapely.from_wkt(v["outline_wkt"])
        issues = found[v["kind"]](tiles[(v["project"], *v["tile"])])
        score = max(
            (i.confidence for i in issues if i.area.intersection(region).area / min(i.area.area, region.area) >= OVERLAP), default=0.0
        )
        if score > 0:
            raw.append(score)
            bad.append(v["verdict"] != "no")
            project.append(v["project"])
    raw, bad, project = np.array(raw), np.array(bad), np.array(project)
    print(f"{len(raw)} reviewed issues still found; {bad.mean():.0%} unreliable (real or cannot tell)")
    curve = calibrate.fit(raw, bad)
    held = np.zeros(len(raw))
    for p in np.unique(project):  # each project predicted by a curve fitted to the others
        held[project == p] = [calibrate.apply(calibrate.fit(raw[project != p], bad[project != p]), x) for x in raw[project == p]]
    print(
        f"left out one project at a time: AUC {auc(held[bad], held[~bad]):.2f}, Brier {np.mean((held - bad) ** 2):.3f} (always the mean: {np.mean((bad.mean() - bad) ** 2):.3f})"
    )
    print(
        f"curve: confidence = 1 / (1 + exp(-({curve[0]:.2f} * raw + {curve[1]:.2f}))); raw 0.2 -> {calibrate.apply(curve, 0.2):.2f}, 0.5 -> {calibrate.apply(curve, 0.5):.2f}, 0.8 -> {calibrate.apply(curve, 0.8):.2f}"
    )
    if not args.dry_run:
        calibrate.save(
            curve,
            f"fitted to {len(raw)} reviews of issues in projects with sharp imagery; target: unreliable (yes or cannot tell) against false alarm",
        )
        print(f"written to {calibrate.CALIBRATION}")


if __name__ == "__main__":
    main()
