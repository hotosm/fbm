"""`finetune-publish-on-pod`: the variants of the fine-tuning benchmark of `finetune_worker.py` on a rented pod, one stage each, after a stage for N = 0.

    uv run finetune-publish-on-pod [--variants a,b] [--dry-run]

Each variant's results, tile scores, retuned settings, split and fine-tuned decoders come back as `outputs/runpod/<run>/out/<variant>.tar` and are unpacked into
`outputs/runpod/<run>/finetune/`. The best variant that finished is packed as a change of the fine-tuning benchmark (named after the variant) and added to the metrics repo
(`training.finetune_publish`): starting the run is the permission; only the best variant of a run (its best PQ over all tiles) is added. Before anything is billed the token has to be able to write to the metrics repo, and `finetune.recipe`
has to cut the pool as the repo's benchmark does; the change is refused again when the runs' split is not the repo's. A change the repo has is not overwritten.
The pod is deleted when the job ends or the cap (FINETUNE_BUDGET dollars, FINETUNE_MAX_HOURS) is reached. The code has to be committed: the results name the commit.
"""

import argparse
import secrets
import sys
import tarfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from finetune import pack
from training import finetune_publish, job
from training.finetune_worker import BASE, BASE_RETUNE, VARIANTS
from training.launch import OUTPUTS, bundle, code_commit, rent, spec
from training.orchestrate import Attempt, Budget
from training.preflight import hf_token
from training.publish import check_write_access
from training.runpod import PREFIX, log

FINETUNE_BUDGET = 10.0  # dollars the pod may cost at most
FINETUNE_MAX_HOURS = 8.0
HERE = Path(__file__).resolve().parent
SRC = HERE.parent
MIN_VCPUS = (16, 12)  # per GPU: the polygons and the scores are made on the CPU
RESERVED_CPUS = 2
MAX_PROCS = 24


def stages(variants: list[str], scorer: str, procs: int) -> list[job.Stage]:
    """N = 0 first, which the variants need; then one stage for each variant, a failure of one leaves the others going."""
    env = {"HOT_SCORER": scorer, "HOT_PROCS": str(procs)}
    return [job.Stage(name, "finetune_worker.py", (name,), env, required=name == BASE) for name in [BASE, *variants]]


def files() -> dict[str, Path]:
    """What the worker needs next to the launcher's bundle: finetune/ and the pipeline modules it reads."""
    return {
        "finetune_worker.py": HERE / "finetune_worker.py",
        **{f"finetune/{f.name}": f for f in sorted((SRC / "finetune").glob("*.py"))},
        "pipeline/steps/__init__.py": SRC / "pipeline" / "steps" / "__init__.py",
        "pipeline/steps/nodata.py": SRC / "pipeline" / "steps" / "nodata.py",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", help=f"comma separated, of {BASE_RETUNE} and {', '.join(VARIANTS)}; default all")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, rent nothing")
    args = parser.parse_args()
    variants = args.variants.split(",") if args.variants else [BASE_RETUNE, *VARIANTS]
    if unknown := [v for v in variants if v != BASE_RETUNE and v not in VARIANTS]:
        sys.exit(f"no variant {unknown}: {', '.join(VARIANTS)}")
    if args.dry_run:
        log("script:\n" + job.render(stages(variants, "<commit>", 8)))
        log("files: " + ", ".join(sorted(files())))
        return
    scorer = code_commit()
    token = hf_token()
    check_write_access(token, finetune_publish.WRITES)
    finetune_publish.check_split()
    run = f"{PREFIX}finetune-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    outdir = OUTPUTS / run

    def script_for(attempt: Attempt) -> str:
        procs = min(MAX_PROCS, max(2, attempt.machine.cpus() - RESERVED_CPUS))
        return job.render(stages(variants, scorer, procs))

    result, _ = rent(
        run,
        outdir,
        Budget(FINETUNE_MAX_HOURS, FINETUNE_BUDGET),
        bundle(files()),
        token,
        script_for,
        list,
        replace(spec(), min_vcpus=MIN_VCPUS),
    )
    found = job.statuses(outdir / "out")
    for name in [BASE, *variants]:
        packed = outdir / "out" / f"{name}.tar"
        if packed.exists():  # a failed stage packs what it finished too
            try:
                with tarfile.open(packed) as tar:
                    tar.extractall(outdir / "finetune", filter="data")
            except tarfile.TarError as error:  # the tar stays in out/ to be unpacked by hand
                log(f"{packed}: not unpacked ({error})")
    finished = [n for n in variants if found.get(n) == 0]
    log(f"finished: {', '.join(finished) or 'none'}; results in {outdir / 'finetune'}")
    if found.get(BASE) == 0:
        trained = [n for n in finished if n in VARIANTS]
        if trained:  # only the best variant of the run goes to the repo: by its best PQ over all tiles with the published settings
            name = max(trained, key=lambda n: pack.best_pq(outdir / "finetune" / n, finetune_publish.MODEL))
            roots = [outdir / "finetune" / n for n in (BASE, BASE_RETUNE, name) if (outdir / "finetune" / n).is_dir()]
            log(f"publishing {name}, the best of {', '.join(trained)}")
            finetune_publish.publish(roots, name, VARIANTS[name].description, outdir / "hub")
    sys.exit(result.code)


if __name__ == "__main__":
    main()
