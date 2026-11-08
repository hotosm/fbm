"""`ship-on-pod`: the models of the model repo, shipped (`training.ship`) from a rented pod, where a model takes minutes and not hours.

    uv run ship-on-pod --dataset hub:LundAISociety/hot-building-segmentation@v1.1 [--models a,b,c] [--skip x,y] [--dry-run]

One pod runs one stage for each model, `ship_worker.py <model>`, from the last model of the catalogue to the first (a queue on another machine, `ship-predictions`, goes from the first). Each model
uploads its predictions, scores and manifest entry itself, as soon as it is done, so what is finished when the money or the time is up is on the hub, and a model in the manifest is skipped when this is started again.
The pod is deleted when the job ends or the cap (SHIP_BUDGET dollars, SHIP_MAX_HOURS) is reached. The code has to be committed: the scores name the commit.
"""

import argparse
import secrets
import sys
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi

from training import job, publish, ship
from training.launch import OUTPUTS, bundle, code_commit, rent
from training.orchestrate import Attempt, Budget
from training.preflight import hf_token
from training.runpod import PREFIX, log

SHIP_BUDGET = 10.0  # dollars the pod may cost at most
SHIP_MAX_HOURS = 24.0
HERE = Path(__file__).resolve().parent
RESERVED_CPUS = 2  # of the pod's, for the rest of the machine (the loader and scoring processes get the others)
MAX_PROCS = 24


def stages(names: list[str], dataset: str, scorer: str, procs: int) -> list[job.Stage]:
    """One stage for each model: a model that fails leaves its status and the next goes on."""
    env = {"HOT_DATASET": dataset, "HOT_SCORER": scorer, "HOT_PROCS": str(procs)}
    return [job.Stage(f"ship-{name}", "ship_worker.py", (name,), env) for name in names]


def pending(available: list[str], shipped: set[str], models: str | None, skip: str | None) -> list[str]:
    """The models to ship, the last of the catalogue first: those asked for, or all that can be run, without the ones in the manifest and the ones to skip."""
    wanted = models.split(",") if models else available
    if unknown := [n for n in wanted if n not in available]:
        sys.exit(f"no model {unknown} in {publish.MODEL_REPO} that can be run: {', '.join(available)}")
    skipped = skip.split(",") if skip else []
    return sorted((n for n in wanted if n not in shipped and n not in skipped), key=available.index, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="hub:<repo>@<revision>: the dataset version to predict")
    parser.add_argument("--models", help="comma separated; default: every model that can be run")
    parser.add_argument("--skip", help="comma separated: models another queue is working on")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, rent nothing")
    args = parser.parse_args()
    names = pending(list(ship.catalogue(HfApi())), ship.shipped_names(), args.models, args.skip)
    if not names:
        sys.exit("every model asked for is in the manifest already")
    log(f"{len(names)} models, last of the catalogue first: {', '.join(names)}")
    if args.dry_run:
        log("script:\n" + job.render(stages(names, args.dataset, "<commit>", 8)))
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
        return job.render(stages(names, args.dataset, scorer, procs))

    result, _ = rent(run, outdir, Budget(SHIP_MAX_HOURS, SHIP_BUDGET), bundle(extra), token, script_for, list)
    found = job.statuses(outdir / "out")
    failed = [n for n in names if found.get(f"ship-{n}") != 0]
    log(
        f"shipped: {', '.join(n for n in names if n not in failed) or 'none'}; not shipped (failed, or not reached): {', '.join(failed) or 'none'}"
    )
    sys.exit(result.code)


if __name__ == "__main__":
    main()
