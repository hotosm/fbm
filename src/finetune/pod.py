"""Run the fine-tuning benchmark on a rented RunPod GPU and collect its results locally."""

import argparse
import secrets
import sys
import tarfile
from datetime import datetime
from pathlib import Path

from finetune import recipe
from training import job
from training.launch import OUTPUTS, SRC, bundle, code_commit, rent
from training.orchestrate import Attempt, Budget
from training.preflight import hf_token
from training.runpod import PREFIX, log

MAX_HOURS = 8.0
BUDGET = 10.0
MAX_WORKERS = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="published hub: model weights")
    parser.add_argument("--dataset", required=True, help="hub: dataset with an explicit revision")
    parser.add_argument("--polygons", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/finetune-runpod"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.weights.startswith("hub:") or not args.dataset.startswith("hub:") or "@" not in args.dataset:
        parser.error("weights and dataset must use hub: paths, with an explicit dataset revision")
    if any(n < 0 or n > recipe.POOL_POLYGONS for n in args.polygons):
        parser.error(f"polygons must be between 0 and {recipe.POOL_POLYGONS}")
    worker_args = [
        "--weights",
        args.weights,
        "--dataset",
        args.dataset,
        "--polygons",
        *map(str, args.polygons),
        "--out",
        "benchmark",
        "--device",
        "cuda",
    ]
    if args.dry_run:
        print(job.render([job.Stage("finetune", "finetune/pod_worker.py", worker_args, {"HOT_SCORER": "<commit>"}, required=True)]))
        return
    scorer = code_commit()
    token = hf_token()
    run = f"{PREFIX}finetune-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    outdir = OUTPUTS / run
    files = job.collect([job.Source(SRC / "finetune", "finetune/")])
    archive = bundle(files)

    def script_for(attempt: Attempt) -> str:
        workers = min(MAX_WORKERS, max(1, attempt.machine.cpus() - 2))
        return job.render(
            [
                job.Stage(
                    "finetune", "finetune/pod_worker.py", [*worker_args, "--workers", str(workers)], {"HOT_SCORER": scorer}, required=True
                )
            ]
        )

    def restore() -> list[Path]:
        saved = outdir / "out" / "finetune.tar"
        return [saved] if saved.exists() else []

    try:
        result, _ = rent(run, outdir, Budget(MAX_HOURS, BUDGET), archive, token, script_for, restore)
    finally:
        saved = outdir / "out" / "finetune.tar"
        if saved.exists():
            destination = args.out / run
            destination.mkdir(parents=True, exist_ok=True)
            with tarfile.open(saved) as tar:
                tar.extractall(destination, filter="data")
            log(f"benchmark results: {destination / 'benchmark'}")
    sys.exit(result.code)


if __name__ == "__main__":
    main()
