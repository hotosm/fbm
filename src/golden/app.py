"""Make a golden validation set: tiles picked in a fixed order, whose labels a human corrects one by one.

    uv run golden-set sample                     # the queue: the train/validation tiles with drone imagery, in the order they are picked
    uv run golden-set bake --tiles 400 --n 200   # the first 400 tiles of the queue, ready for the editor, on the hub; 200 to accept
    uv run golden-set pull                       # the reviews made in the editor, as labels/*.geojson and reviews.jsonl
    uv run golden-set export --version 0.4       # a dataset version with the accepted tiles as validation, the rest as train

`sample` writes `queue.jsonl` and `queue.json` to `--out` (default outputs/golden_set_drone); see `golden.sample` for the order.
Only projects whose imagery is sharper than the dataset's z19 tiles (drone, 2-13 cm/px) are in it, as the labels are
corrected on that imagery; the satellite projects (0.3-0.7 m/px) stay in train. `--all-imagery` takes every project.
The first n tiles of the queue are the set of size n, so asking for 200 later keeps the first 100.

The editor (create-golden-set, a React app) is a static Hugging Face Space: `bake` writes what it shows of each tile to a
private dataset repo, and each reviewer takes a batch of tiles from the queue and commits their reviews of it there in
one commit; see `golden.hub` for the repo's layout. `pull` writes the committed reviews to `labels/<project>_<x>_<y>.geojson`
(the corrected labels in lon/lat, cut to the tile, and whether the tile was accepted or rejected as unusable) and logs
them to `reviews.jsonl`. A rejected tile does not count: the queue goes on until n tiles are accepted.

`export` writes a dataset version: the accepted tiles with their corrected labels are the validation split, the rest of
the old train and validation splits is train, and test is unchanged.
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from golden import hub, sample
from golden.tiles import drone_projects
from pipeline.layout import open_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "golden_set_drone"  # the first set, from every project, is in outputs/golden_set
DATASET = "hub:LundAISociety/hot-building-segmentation@v0.3"


def cmd_sample(args: argparse.Namespace) -> None:
    if (args.out / "queue.jsonl").exists() and not args.force:
        sys.exit(f"{args.out / 'queue.jsonl'} exists: the queue must not change under a set being reviewed (--force to rewrite it)")
    print(f"describing the tiles of {args.dataset} by the buildings of {args.predictions}…", file=sys.stderr)
    ds = open_dataset(args.dataset)
    tiles = sample.tile_features(ds, args.predictions)
    drone: dict[int, float | None] = {}
    if not args.all_imagery:  # the set is corrected on drone imagery; the satellite projects stay in train
        drone = drone_projects(ds)
        tiles = [t for t in tiles if drone[t.project_id] is not None]
        print(f"{sum(v is not None for v in drone.values())} of {len(drone)} projects have drone imagery: {len(tiles)} tiles", file=sys.stderr)
    order, strata, th = sample.queue(tiles, args.seed, args.project_power, args.stratum_power)
    meta = {
        "dataset": args.dataset,
        "predictions": args.predictions,
        "seed": args.seed,
        "project_power": args.project_power,
        "stratum_power": args.stratum_power,
        "drone_only": not args.all_imagery,
        "drone_projects": {str(p): v for p, v in sorted(drone.items()) if v is not None},
        "thresholds": th.__dict__,
        "tiles": len(order),
        "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sample.write_queue(args.out, tiles, order, strata, meta)
    print(f"wrote the queue of {len(order)} tiles to {args.out / 'queue.jsonl'}")


def cmd_bake(args: argparse.Namespace) -> None:
    hub.bake(args.out, args.repo, args.tiles, args.n, args.stage or args.out / "hub", upload=not args.no_upload)


def cmd_pull(args: argparse.Namespace) -> None:
    print(f"wrote {hub.pull(args.out, args.repo)} new reviews to {args.out / 'labels'}")


def cmd_export(args: argparse.Namespace) -> None:
    from golden.export import export

    manifest = export(args.out, args.to or ROOT / "outputs" / f"v{args.version}", args.version, args.base)
    print(f"wrote version {manifest['dataset']['version']} ({manifest['dataset']['tiles']} tiles) to {args.to or ROOT / 'outputs' / f'v{args.version}'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="folder of the queue and the reviews (default outputs/golden_set_drone)")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("sample", help="write the queue")
    p.add_argument("--dataset", default=DATASET, help="dataset version: a folder or hub:<repo>@<revision>")
    p.add_argument("--predictions", default=sample.PREDICTION_SET, help="the prediction set that describes the tiles")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project-power", type=float, default=sample.PROJECT_POWER, help="projects weigh tiles ** this (1: in proportion)")
    p.add_argument("--stratum-power", type=float, default=sample.STRATUM_POWER, help="strata weigh tiles ** this within a project")
    p.add_argument("--force", action="store_true", help="rewrite an existing queue")
    p.add_argument("--all-imagery", action="store_true", help="also the projects with no imagery sharper than the dataset's (satellite)")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("bake", help="put the first tiles of the queue on the hub for the editor")
    p.add_argument("--repo", default=hub.REPO, help="the dataset repo the editor reads and commits to")
    p.add_argument("--tiles", type=int, default=400, help="how many tiles of the queue to bake")
    p.add_argument("--n", type=int, default=200, help="tiles to accept into the set")
    p.add_argument("--stage", type=Path, help="folder the tiles are baked to before the upload (default <out>/hub)")
    p.add_argument("--no-upload", action="store_true", help="only write the stage folder")
    p.set_defaults(func=cmd_bake)

    p = sub.add_parser("pull", help="write the reviews committed to the hub to labels/")
    p.add_argument("--repo", default=hub.REPO)
    p.set_defaults(func=cmd_pull)

    p = sub.add_parser("export", help="write the dataset version with the golden set as validation")
    p.add_argument("--version", type=float, required=True, help="the version number of the result, e.g. 0.4")
    p.add_argument("--to", type=Path, help="output folder (default outputs/v<version>)")
    p.add_argument("--base", help="the version the tiles come from (default: the queue's); it must have the same tiles and images, as v0.0 has for v0.3")
    p.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
