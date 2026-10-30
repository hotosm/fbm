"""Score the projects and tiles of an audit per building: the strength of their issues divided by the number of buildings they hold.

    uv run python scripts/scores.py --issues build/audit/all.csv

The score of a tile or project in `run.py` counts a tile as flagged however many buildings it has, so a dense project scores high
simply because it has more to go wrong in each tile. Here the raw scores of the issues (those of `--tile-min` or more) are added up
and divided by the buildings: the labels of at least `A_MIN` px² of the audited tiles (a building cut by a tile border counts once in
each tile, as its issues do). 0.1 means the issues add up to one building in ten, a score over 1 means more issues than buildings (the
ghosts are buildings the labels do not have, so they can push it there). A project with few buildings has a noisy score (four buildings
and two issues make 0.5), so `score_shrunk` is the project's strength plus `--shrink` buildings' worth of the overall average, over its
buildings plus `--shrink`: it is the score for ranking projects. Writes `<issues>.per_building.projects.csv` and `.tiles.csv`.
"""

# pyright: basic
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import A_MIN, label_shapes, project_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--issues", type=Path, default=Path("build/audit/all.csv"))
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--tile-min", type=float, default=0.3, help="the issues with this raw score or more are counted")
    parser.add_argument(
        "--shrink", type=float, default=300.0, help="buildings of the overall average that are added to every project's score_shrunk"
    )
    args = parser.parse_args()
    projects = list(csv.DictReader(args.issues.with_suffix(".projects.csv").open()))
    audited = {int(p["project_id"]): p for p in projects}
    weight: dict[tuple[int, int, int], float] = defaultdict(float)
    for r in csv.DictReader(args.issues.open()):
        if float(r["raw"]) >= args.tile_min:
            weight[(int(r["project_id"]), int(r["tile_x"]), int(r["tile_y"]))] += float(r["raw"])
    ds = open_dataset(args.dataset)
    buildings: dict[tuple[int, int, int], int] = {}
    for project in audited:
        for row in ds.rows(project_rows(ds, project)):
            key = (row["project_id"], row["tile_x"], row["tile_y"])
            buildings[key] = sum(s.area >= A_MIN for s in label_shapes(row["labels"], key))
    overall = sum(weight.get(k, 0.0) for k in buildings) / max(sum(buildings.values()), 1)
    out = []
    for project, p in audited.items():
        keys = [k for k in buildings if k[0] == project]
        n = sum(buildings[k] for k in keys)
        total = sum(weight.get(k, 0.0) for k in keys)
        shrunk = (total + args.shrink * overall) / (n + args.shrink)
        out.append((project, p["name"], p["country"], int(p["tiles"]), n, total, total / n if n else 0.0, shrunk, float(p["score"])))
    old_rank = {row[0]: i for i, row in enumerate(sorted(out, key=lambda r: -r[8]), 1)}
    out.sort(key=lambda r: -r[7])  # by the shrunk score
    path = args.issues.with_suffix(".per_building.projects.csv")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "project_id",
                "name",
                "country",
                "tiles",
                "buildings",
                "issue_strength",
                "score_per_building",
                "score_shrunk",
                "rank",
                "rank_per_tile_score",
            ]
        )
        for rank, (project, name, country, tiles, n, total, score, shrunk, _) in enumerate(out, 1):
            writer.writerow([project, name, country, tiles, n, f"{total:.1f}", f"{score:.4f}", f"{shrunk:.4f}", rank, old_rank[project]])
    tiles_path = args.issues.with_suffix(".per_building.tiles.csv")
    with tiles_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "tile_x", "tile_y", "buildings", "issue_strength", "score_per_building"])
        for key, total in sorted(weight.items(), key=lambda kv: -kv[1] / max(buildings.get(kv[0], 0), 1)):
            if key in buildings:
                writer.writerow([*key, buildings[key], f"{total:.2f}", f"{total / max(buildings[key], 1):.4f}"])
    print(f"{len(out)} projects in {path}, tiles in {tiles_path}")


if __name__ == "__main__":
    main()
