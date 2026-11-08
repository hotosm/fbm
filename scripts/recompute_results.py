"""Make the `results/<benchmark>.json` of every model of a clone of the metrics repo again from its stored tile scores (after the method of `predictions.score.results` changed).

    uv run python scripts/recompute_results.py <clone of hot-metrics> <benchmark id>

Nothing is predicted or scored again: the counts per tile are in `models/<model>/tile_scores/<benchmark>.parquet`. The polygon settings each result recorded are kept. The scorer is the commit of this
checkout, which has to be clean. The files are only written to the clone; uploading them is a separate step.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from predictions.format import SCHEMA_FILE
from predictions.score import load_benchmark, load_schema, results, scorer_commit, tile_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clone", type=Path)
    parser.add_argument("benchmark")
    args = parser.parse_args()
    benchmark = load_benchmark(args.clone / "benchmarks" / args.benchmark)
    schema, scorer = load_schema(SCHEMA_FILE), scorer_commit(Path(__file__).resolve())
    for folder in sorted((args.clone / "models").iterdir()):
        path = folder / "results" / f"{args.benchmark}.json"
        if not path.exists():
            continue
        settings: dict[str, float] = json.loads(path.read_text())["settings"]
        content = results(
            benchmark,
            schema,
            tile_counts(benchmark, folder / "tile_scores" / f"{args.benchmark}.parquet"),
            scorer=scorer,
            scored_at=date.today().isoformat(),
            settings=settings,
        )
        path.write_text(json.dumps(content, indent=1) + "\n")
        print(f"{folder.name}: {path}")


if __name__ == "__main__":
    main()
