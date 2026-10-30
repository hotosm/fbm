"""Run the detectors over a dataset version and write what they find.

The generated dataset gets its `ignore.parquet` from the same audit (`pipeline.steps.audit.run`, see `pipeline.steps.audit.weights`); this
is the tool for looking at what the audit finds:

    uv run python scripts/run.py --dataset build/v1.1 --workers 5 --out build/audit/all.csv

One row per issue: kind, tile key, confidence (the probability that the label there is unreliable, `calibrate.py`), the raw score it comes
from (the one to rank by), the area in px² and its outline (WKT, px of the tile), and the details of the detector. Next to the file
are `<name>.tiles.csv` (a score for each tile with an issue), `<name>.projects.csv` (the score of each project, and its issues per 100 tiles) and
`<name>.top.csv` (the highest scoring issues of each kind). A tile's score is 1 - the product of (1 - raw score) over its issues with a raw
score of `--tile-min` or more, so that several issues add up; a project's score is the mean of the scores of its tiles, a tile with no issue
counting 0.
Satellite projects, whose imagery is too poor to judge the labels by, and tiles that a model has no predictions for (the fAIr projects) are skipped.

"""

# pyright: basic
import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import shapely

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import KINDS, Issue, sharp_projects
from pipeline.steps.audit.run import audit_project


def write_issues(issues: Sequence[Issue], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["kind", "project_id", "tile_x", "tile_y", "confidence", "raw", "area_px2", "outline_wkt", "detail"])
        for i in issues:
            writer.writerow(
                [
                    i.kind,
                    *i.key,
                    f"{i.confidence:.4f}",
                    f"{i.detail.get('raw', i.confidence):.4f}",
                    f"{i.area.area:.1f}",
                    shapely.to_wkt(i.area, rounding_precision=1),
                    json.dumps(i.detail),
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="build/v1.1", help="a dataset version: a folder or hub:<repo>@<revision>")
    parser.add_argument("--kind", choices=KINDS, help="only this kind of issue; default: all")
    parser.add_argument("--project", type=int, action="append", help="only this project (repeat for several); default: every project")
    parser.add_argument("--include-satellite", action="store_true", help="also the projects with no imagery sharper than the dataset's")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tiles of each project")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="projects audited at a time, each in its own process (each holds the models' predictions, about 1 GB)",
    )
    parser.add_argument("--out", type=Path, help="write the issues here (CSV)")
    parser.add_argument(
        "--min-score", type=float, default=0.15, help="keep the issues with this raw score or more (below it the detectors only see noise)"
    )
    parser.add_argument("--strong", type=float, default=0.5, help="count the issues with this raw score or more in the summary")
    parser.add_argument("--top", type=int, default=15, help="the highest scoring issues of each kind to list")
    parser.add_argument("--tile-min", type=float, default=0.3, help="the issues with this raw score or more make up the score of a tile")
    args = parser.parse_args()
    kinds = [args.kind] if args.kind else list(KINDS)
    ds = open_dataset(args.dataset)
    wanted = set(args.project or ds.projects)
    sharp = sharp_projects()
    skipped = sorted(p for p in wanted if p not in sharp) if not args.include_satellite else []
    projects = sorted((p for p in wanted if p not in skipped), key=lambda p: -ds.projects[p]["tiles"])  # the big ones first
    if skipped:
        print(f"skipping {len(skipped)} projects without sharper imagery: {skipped}", flush=True)
    issues: list[Issue] = []
    tiles_of: Counter[int] = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {p: pool.submit(audit_project, args.dataset, p, args.limit, kinds, args.min_score) for p in projects}
        for done, (project, future) in enumerate(futures.items(), 1):
            tiles, found = future.result()
            tiles_of[project] = tiles
            issues += found
            print(f"[{done}/{len(projects)}] project {project}: {tiles} tiles, {len(found)} issues", flush=True)
    if args.out:  # before the summaries, so that a failure there cannot lose the run
        write_issues(issues, args.out)
        print(f"{len(issues)} issues in {args.out}", flush=True)
    # the score of a tile: 1 - the product of (1 - raw score) over its issues, so that several issues add up
    tile_score: dict[tuple[int, int, int], float] = {}
    tile_issues: Counter[tuple[int, int, int]] = Counter()
    strongest: dict[tuple[int, int, int], tuple[float, str]] = {}
    for i in issues:
        raw = i.detail["raw"]
        if raw >= args.tile_min:
            tile_score[i.key] = 1 - (1 - tile_score.get(i.key, 0.0)) * (1 - raw)
            tile_issues[i.key] += 1
            strongest[i.key] = max(strongest.get(i.key, (0.0, "")), (raw, i.kind))
    summary = []
    for project, tiles in sorted(tiles_of.items()):
        if tiles:  # no predictions for it
            mine = [s for key, s in tile_score.items() if key[0] == project]
            counts = [sum(1 for i in issues if i.key[0] == project and i.kind == k and i.detail["raw"] >= args.strong) for k in kinds]
            summary.append(
                (
                    project,
                    ds.projects[project]["name"],
                    ds.projects[project]["country"],
                    tiles,
                    sum(mine) / tiles,
                    sum(s >= 0.5 for s in mine) / tiles,
                    *(100 * c / tiles for c in counts),
                )
            )
    summary.sort(key=lambda row: -row[4])
    print(
        f"{'project':>7} {'tiles':>6} {'score':>6} {'>=0.5':>6}   "
        + " ".join(f"{k[:6]:>7}" for k in kinds)
        + f"   issues per 100 tiles with a raw score >= {args.strong}"
    )
    for project, _, _, tiles, score, share, *rates in summary:
        print(f"{project:>7} {tiles:>6} {score:6.3f} {share:6.0%}   " + " ".join(f"{x:7.1f}" for x in rates))
    top: list[Issue] = []
    for k in kinds:
        top += sorted((i for i in issues if i.kind == k), key=lambda i: (-i.detail["raw"], -i.area.area))[
            : args.top
        ]  # ties by the area the issue affects
    if args.out:
        with args.out.with_suffix(".projects.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["project_id", "name", "country", "tiles", "score", "share_of_tiles_over_0.5", *(f"{k}_per_100_tiles" for k in kinds)]
            )
            writer.writerows([[p, n, c, t, f"{s:.4f}", f"{h:.4f}", *(f"{x:.2f}" for x in rates)] for p, n, c, t, s, h, *rates in summary])
        with args.out.with_suffix(".tiles.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["project_id", "tile_x", "tile_y", "score", "issues", "strongest_kind", "strongest_raw"])
            for key, score in sorted(tile_score.items(), key=lambda kv: -kv[1]):
                writer.writerow([*key, f"{score:.4f}", tile_issues[key], strongest[key][1], f"{strongest[key][0]:.4f}"])
        write_issues(top, args.out.with_suffix(".top.csv"))
        print(
            f"project scores in {args.out.with_suffix('.projects.csv')}, tile scores in {args.out.with_suffix('.tiles.csv')}, the top {args.top} of each kind in {args.out.with_suffix('.top.csv')}"
        )


if __name__ == "__main__":
    main()
