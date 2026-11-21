"""Pack the runs of one fine-tune variant as a change of the fine-tuning benchmark, in the layout of the metrics repo (`finetuning/<model>/`):

    benchmark.json                    the projects, the pool of each in the order it is taken, and the number of eval tiles: two changes are comparable on the same file
    changes/<id>/change.json          id, description, the commit that scored it, the date, the model, the dataset, the recipe
    changes/<id>/results.json         `published`: N -> the results with the published watershed settings, N = 0 included (the baseline);
                                      `wspool` / `wsboth`: N -> {finetuned, baseline}, both scored with the settings retuned on what that N has
    changes/<id>/tile_scores.parquet  the counts of every eval tile in every table: `settings`, `n` and `decoder` say which, then the columns of `predictions.score`

The runs are those of `finetune.cli`: `<model>-p<N>` (N = 0, the published decoder), `<model>-p<N>-matched<M>` (the fine-tune), and `...-ws<source>[<N>]` (scored again with
retuned settings). They can be in several folders (the pod makes N = 0 and its retunes in other stages than the variant). Nothing is uploaded here.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from predictions.score import Json

PUBLISHED = "published"  # the watershed settings of a table: the model's own
FINETUNED, BASELINE = "finetuned", "baseline"  # the entries of a retuned table
SCORES = "tile_scores"
RUN = re.compile(r"(?P<model>.+)-p(?P<n>\d+)(?P<matched>-matched\d+)?(?:-ws(?P<source>[a-z]+?)(?P<again>\d+)?)?")


class Run(NamedTuple):
    id: str
    root: Path  # the folder with results/ and models/ that has it
    n: int
    finetuned: bool
    source: str | None  # the retune's source (pool, both), None for the published settings
    again: int | None  # the N a retuned N = 0 was retuned for


def _load(path: Path) -> dict[str, Json]:
    content: Json = json.loads(path.read_text())
    if not isinstance(content, dict):
        raise SystemExit(f"{path}: not a results file")
    return content


def runs(roots: Sequence[Path], model: str) -> list[Run]:
    """Every scored run of `model` in the folders; a run found twice is an error, the folders were meant to hold different runs."""
    found: dict[str, Run] = {}
    for root in roots:
        for path in sorted((root / "results").glob(f"{model}-p*.json")):
            match = RUN.fullmatch(path.stem)
            if match is None or match["model"] != model:
                continue
            if path.stem in found:
                raise SystemExit(f"{path}: the run {path.stem} is in two folders")
            again = match["again"]
            found[path.stem] = Run(
                path.stem, root, int(match["n"]), match["matched"] is not None, match["source"], int(again) if again else None
            )
    return list(found.values())


def _tiles(run: Run, settings: str, decoder: str) -> pa.Table:
    """The tile scores of every project of a run, with the columns that say which table they are of in front."""
    files = sorted((run.root / "models" / run.id / SCORES).glob("*.parquet"))
    if not files:
        raise SystemExit(f"{run.root / 'models' / run.id / SCORES}: no tile scores")
    table = pa.concat_tables([pq.read_table(f) for f in files])
    rows = table.num_rows
    front = {"settings": pa.array([settings] * rows), "n": pa.array([run.n] * rows, pa.int32()), "decoder": pa.array([decoder] * rows)}
    return pa.table({**front, **{name: table.column(name) for name in table.column_names}})


def _benchmark(roots: Sequence[Path], model: str, dataset: Json, baseline: pa.Table) -> dict[str, Json]:
    """benchmark.json: the split the runs used, from the pool of each project and the eval tiles of the baseline (N = 0, published settings)."""
    eval_tiles = [str(p) for p in baseline.column("project_id").to_pylist()]
    projects: dict[str, Json] = {}
    split: dict[str, Json] = {}
    for root in roots:
        for folder in sorted((root / "projects").glob("*/pool.json")):
            pool = _load(folder)
            split = {"pool_polygons": pool["pool_polygons"], "seed": pool["seed"]}
            projects[folder.parent.name] = {"pool": pool["tiles"], "eval_tiles": eval_tiles.count(folder.parent.name)}
    if not projects:
        raise SystemExit(f"{[str(r) for r in roots]}: no projects/<id>/pool.json, the split of the runs is not known")
    return {
        "model": model,
        "dataset": dataset,
        **split,
        "projects": dict(sorted(projects.items())),
        "description": "pool: the tiles a fine-tune takes from, in order, as [tile_x, tile_y, labels]; a fine-tune on N labels takes the shortest start "
        "of it that holds N; the eval tiles are the rest of the project",
    }


def pack(roots: Sequence[Path], model: str, change: str, description: str, out: Path, benchmark: dict[str, Json] | None = None) -> Path:
    """Pack the runs of `model` in `roots` as the change `change` under `out`; the folder of the change. `benchmark` is the benchmark.json the metrics repo has: the
    runs have to be on that split, or the change would not be comparable with the others."""
    folder = out / "finetuning" / model / "changes" / change
    if folder.exists():
        raise SystemExit(f"{folder}: the change {change} is already packed, give the new one another id")
    found = runs(roots, model)
    base = [r for r in found if r.n == 0 and r.source is None]
    trained = [r for r in found if r.finetuned and r.source is None]
    if len(base) != 1 or not trained:
        raise SystemExit(f"{[str(r) for r in roots]}: need the N = 0 run and at least one fine-tune with the published settings")
    results = {r.id: _load(r.root / "results" / f"{r.id}.json") for r in found}
    first = results[trained[0].id]["finetune"]
    stamp = (results[trained[0].id]["scorer"], first["recipe"] if isinstance(first, dict) else None)
    for r in trained[1:]:
        other = results[r.id]["finetune"]
        if (results[r.id]["scorer"], other["recipe"] if isinstance(other, dict) else None) != stamp:
            raise SystemExit(f"{r.id}: made at another commit or with another recipe than {trained[0].id}")
    assert isinstance(first, dict)

    published: dict[str, Json] = {str(r.n): results[r.id] for r in sorted([*base, *trained], key=lambda r: r.n)}
    tables: dict[str, Json] = {PUBLISHED: published}
    tiles = [_tiles(r, PUBLISHED, FINETUNED if r.finetuned else BASELINE) for r in [*base, *trained]]
    for source in sorted({r.source for r in found if r.source}):
        by_n: dict[str, Json] = {}
        for r in sorted((r for r in found if r.source == source and r.finetuned), key=lambda r: r.n):
            retuned = [b for b in found if b.source == source and not b.finetuned and b.again == r.n]
            if len(retuned) != 1:
                print(f"{r.id}: left out, no N = 0 retuned for N = {r.n} with the same source to compare it with")
                continue
            by_n[str(r.n)] = {FINETUNED: results[r.id], BASELINE: results[retuned[0].id]}
            tiles += [_tiles(r, source, FINETUNED), _tiles(retuned[0], source, BASELINE)]
        if by_n:
            tables[source] = by_n
    scores = pa.concat_tables(tiles)

    content = _benchmark(roots, model, first["dataset"], _tiles(base[0], PUBLISHED, BASELINE))
    if benchmark is not None and benchmark != content:
        raise SystemExit(
            "the runs are on another split than the benchmark.json of the metrics repo (pool, seed or eval tiles): not comparable, not packed"
        )
    (out / "finetuning" / model).mkdir(parents=True, exist_ok=True)
    (out / "finetuning" / model / "benchmark.json").write_text(json.dumps(content, indent=1) + "\n")

    folder.mkdir(parents=True)
    (folder / "change.json").write_text(
        json.dumps(
            {
                "id": change,
                "description": description,
                "commit": stamp[0],
                "date": results[trained[0].id]["scored_at"],
                "model": first["model"],
                "dataset": first["dataset"],
                "recipe": first["recipe"],
                "polygons": sorted(r.n for r in trained),
                "settings": [PUBLISHED, *sorted(t for t in tables if t != PUBLISHED)],
            },
            indent=1,
        )
        + "\n"
    )
    (folder / "results.json").write_text(json.dumps({"format": 1, **tables}, indent=1) + "\n")
    pq.write_table(scores, folder / f"{SCORES}.parquet", compression="zstd")
    return folder


def best_pq(root: Path, model: str) -> float:
    """The highest PQ over all tiles of the fine-tunes in `root` with the published watershed settings, over every N."""
    scores: list[float] = []
    for run in runs([root], model):
        if not run.finetuned or run.source is not None:
            continue
        everything = _load(root / "results" / f"{run.id}.json")["slices"]
        entry = everything["all"]["pq"] if isinstance(everything, dict) and isinstance(everything["all"], dict) else None
        if not isinstance(entry, dict) or not isinstance(entry["value"], float):
            raise SystemExit(f"{run.id}: no PQ over all tiles")
        scores.append(entry["value"])
    if not scores:
        raise SystemExit(f"{root}: no fine-tune scored")
    return max(scores)
