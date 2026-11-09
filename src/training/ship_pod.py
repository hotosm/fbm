"""`ship-on-pod`: the models of the model repo, shipped (`training.ship`) from a rented pod, where a model takes minutes and not hours.

    uv run ship-on-pod --dataset hub:LundAISociety/hot-building-segmentation@v1.1 [--models a,b,c] [--skip x,y] [--dry-run]

One pod runs one stage for each model, `ship_worker.py <model>`, from the last model of the catalogue to the first (a queue on another machine, `ship-predictions`, goes from the first). Each model
uploads its predictions, scores and manifest entry itself, as soon as it is done, so what is finished when the money or the time is up is on the hub, and a model in the manifest is skipped when this is started again.
The pod is deleted when the job ends or the cap (SHIP_BUDGET dollars, SHIP_MAX_HOURS) is reached. The code has to be committed: the scores name the commit.
"""

import argparse
import secrets
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi

from training import job, publish, ship
from training.launch import OUTPUTS, bundle, code_commit, rent, spec
from training.orchestrate import Attempt, Budget
from training.preflight import hf_token
from training.runpod import PREFIX, log

SHIP_BUDGET = 10.0  # dollars the pod may cost at most
SHIP_MAX_HOURS = 24.0
HERE = Path(__file__).resolve().parent
MIN_VCPUS = (16, 12)  # per GPU: the sweep is CPU-bound, and on 8 vCPUs one model's sweep took over 90 minutes
RESERVED_CPUS = 2  # of the pod's, for the rest of the machine (the loader and scoring processes get the others)
MAX_PROCS = 24


def stages(names: list[str], dataset: str, scorer: str, procs: int, check: bool = False) -> list[job.Stage]:
    """One stage for each model: a model that fails leaves its status and the next goes on."""
    env = {"HOT_DATASET": dataset, "HOT_SCORER": scorer, "HOT_PROCS": str(procs), **({"HOT_CHECK": "1"} if check else {})}
    return [job.Stage(f"ship-{name}", "ship_worker.py", (name,), env) for name in names]


def pending(available: list[str], shipped: set[str], models: str | None, skip: str | None) -> list[str]:
    """The models to ship, the last of the catalogue first: those asked for, or all that can be run, without the ones in the manifest and the ones to skip."""
    wanted = models.split(",") if models else available
    if unknown := [n for n in wanted if n not in available]:
        sys.exit(f"no model {unknown} in {publish.MODEL_REPO} that can be run: {', '.join(available)}")
    skipped = skip.split(",") if skip else []
    return sorted((n for n in wanted if n not in shipped and n not in skipped), key=available.index, reverse=True)


def compare(outdir: Path, name: str, revision: str) -> None:
    """A check run's scores (copied off the pod) against the ones of the same model on the hub: the results of every slice, and the tiles whose counts differ."""
    import json
    import tarfile

    import numpy as np
    import pyarrow.parquet as pq

    from predictions.models._common import hf_hub_download
    from predictions.score import TILE_COUNTS

    with tarfile.open(outdir / "out" / f"{name}.metrics.tar") as tar:
        tar.extractall(outdir / "check", filter="data")
    here = outdir / "check" / "models" / name
    hub = {
        kind: Path(hf_hub_download(publish.METRICS_REPO, f"models/{name}/{kind}/{revision}.{ext}", None, "dataset"))
        for kind, ext in (("results", "json"), ("tile_scores", "parquet"))
    }
    now, then = json.loads((here / "results" / f"{revision}.json").read_text()), json.loads(hub["results"].read_text())
    log(f"{name}: the pod's results against the hub's (weighted PQ minus the baseline's, 80% interval)")
    for key in ("all", "split=train", "split=validation", "split=test"):
        a, b = now["slices"][key]["pq"], then["slices"][key]["pq"]
        log(
            f"  {key:18} pod {a['value']:.4f} [{a['low']:.4f}, {a['high']:.4f}]   hub {b['value']:.4f} [{b['low']:.4f}, {b['high']:.4f}]   difference {a['value'] - b['value']:+.4f}"
        )
    mine, theirs = pq.read_table(here / "tile_scores" / f"{revision}.parquet"), pq.read_table(hub["tile_scores"])
    if mine["tile_id"].to_pylist() != theirs["tile_id"].to_pylist():
        log("  the two files have different tiles")
        return
    log(f"  settings: pod {now['settings']}\n            hub {then['settings']}")
    for column in TILE_COUNTS[:3]:
        x, y = np.asarray(mine[column]), np.asarray(theirs[column])
        log(f"  {column}: {int(x.sum())} against {int(y.sum())}; {int((x != y).sum())} of {len(x)} tiles differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="hub:<repo>@<revision>: the dataset version to predict")
    parser.add_argument("--models", help="comma separated; default: every model that can be run")
    parser.add_argument("--skip", help="comma separated: models another queue is working on")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, rent nothing")
    parser.add_argument(
        "--check",
        action="store_true",
        help="with one model of --models that is shipped already: predict and score it on the pod, upload nothing, and compare the scores with the ones on the hub",
    )
    args = parser.parse_args()
    available = list(ship.catalogue(HfApi()))
    if args.check:
        if not args.models or "," in args.models or args.models not in available:
            sys.exit("--check takes exactly one model of the catalogue in --models")
        names = [args.models]
    else:
        names = pending(available, ship.shipped_names(), args.models, args.skip)
    if not names:
        sys.exit("every model asked for is in the manifest already")
    log(f"{len(names)} models, last of the catalogue first: {', '.join(names)}")
    if args.dry_run:
        log("script:\n" + job.render(stages(names, args.dataset, "<commit>", 8, args.check)))
        return
    token = hf_token()
    publish.check_write_access(token)  # before anything is billed
    scorer = code_commit()
    run = f"{PREFIX}ship-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    outdir = OUTPUTS / run
    extra = {
        "ship_worker.py": HERE / "ship_worker.py",
        "training/ship.py": HERE / "ship.py",
        "training/publish.py": HERE / "publish.py",
    }

    def script_for(attempt: Attempt) -> str:
        procs = min(MAX_PROCS, max(2, attempt.machine.cpus() - RESERVED_CPUS))
        return job.render(stages(names, args.dataset, scorer, procs, args.check))

    result, _ = rent(
        run, outdir, Budget(SHIP_MAX_HOURS, SHIP_BUDGET), bundle(extra), token, script_for, list, replace(spec(), min_vcpus=MIN_VCPUS)
    )
    found = job.statuses(outdir / "out")
    failed = [n for n in names if found.get(f"ship-{n}") != 0]
    log(
        f"shipped: {', '.join(n for n in names if n not in failed) or 'none'}; not shipped (failed, or not reached): {', '.join(failed) or 'none'}"
    )
    if args.check and not failed:
        compare(outdir, names[0], args.dataset.rpartition("@")[2])
    sys.exit(result.code)


if __name__ == "__main__":
    main()
