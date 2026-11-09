"""Make the `results/<benchmark>.json` of every model of a clone of the metrics repo again from its stored tile scores (after the method of `predictions.score.results` changed).

    uv run python scripts/recompute_results.py <clone of hot-metrics> <benchmark id> [--sync]

Nothing is predicted or scored again: the counts per tile are in `models/<model>/tile_scores/<benchmark>.parquet`. `--sync` first brings the clone up to date with the metrics repo (the tile scores of
every model, the benchmark), so the results are made for all of them. The polygon settings each result recorded are kept. Every model is compared with the baseline (`predictions.score.BASELINE`), which has
to be in the clone. The scorer is the commit of this checkout, which has to be clean. The files are only written to the clone; uploading them is a separate step.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from huggingface_hub import snapshot_download  # pyright: ignore[reportUnknownVariableType]  # its `user_agent: dict` is a bare dict

from predictions.format import METRICS_REPO, SCHEMA_FILE
from predictions.score import baseline_counts, load_benchmark, load_schema, results, scorer_commit, tile_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", type=Path)
    parser.add_argument("benchmark")
    parser.add_argument(
        "--sync", action="store_true", help="first download the clone's files from the metrics repo (tile scores, results, the benchmark)"
    )
    args = parser.parse_args()
    scorer = scorer_commit(Path(__file__).resolve())
    if args.sync:
        snapshot_download(METRICS_REPO, repo_type="dataset", local_dir=args.clone)
    benchmark = load_benchmark(args.clone / "benchmarks" / args.benchmark)
    schema = load_schema(SCHEMA_FILE)
    for folder in sorted((args.clone / "models").iterdir()):
        path = folder / "results" / f"{args.benchmark}.json"
        if not path.exists():
            continue
        settings: dict[str, float] = json.loads(path.read_text())["settings"]
        content = results(
            benchmark,
            schema,
            tile_counts(benchmark, folder / "tile_scores" / f"{args.benchmark}.parquet"),
            baseline_counts(benchmark, folder.name),
            scorer=scorer,
            scored_at=date.today().isoformat(),
            settings=settings,
        )
        path.write_text(json.dumps(content, indent=1) + "\n")
        print(f"{folder.name}: {path}")


if __name__ == "__main__":
    main()
