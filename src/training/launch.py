# one command: uv run train-model <hf-dataset-link> --revision <tag> --name <model> --description <text>   trains the building segmenter on a dataset in the pipeline.layout format on a RunPod GPU pod,
# makes the strided predictions and scores on the pod and uploads the model folder, the predictions and the scores
# flow: preflight (cheap, before any billing) -> pod -> ship the job -> follow its log, copy the results after every epoch -> pull results -> delete the pod -> publish (training/publish.py)
# what stops a forgotten pod, outermost last:
#   1. orchestrate.execute: try/finally, with SIGTERM/SIGHUP turned into exceptions so a kill and a closed terminal still tear down; ^C is ignored while tearing down
#   2. a detached watchdog process (own session) that tears the run down if this process dies without cleaning up (kill -9) or the budget's hours (+ grace) pass
#   3. a timer on the pod itself (runpodctl remove pod) that fires after the hours (+ grace), for the case that this process and its watchdog are both gone
#   4. `uv run train-model --reap` lists / deletes leftover pods by name; every run also warns at start if there are any
"""The `train-model` command: the arguments, the stages of the job, what is published of a finished one."""

import argparse
import dataclasses
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import NamedTuple, NoReturn

from training import job, publish, speed
from training.const import BUDGET, CLOUDS, CUDA, GPUS, IMAGE, MAX_HOURS, MIN_DRIVER, MIN_VCPU, POD_DISK_GB, SLOW_FRAC
from training.hot_worker.config import ENCODER, Config, parse_args
from training.js import JSON, num
from training.orchestrate import Attempt, Budget, Plan, Result, Timeline, execute, write_timeline
from training.pods import PodSpec, RunPodCloud
from training.preflight import check_hf, dataset_id, hf_token
from training.runpod import PREFIX, RunPod, api_key, log, reap, watchdog

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
OUTPUTS = SRC.parent / "outputs" / "runpod"  # gitignored; a run lands in outputs/runpod/<run>
RESUME_FILES = (
    "resume.pt",
    "dinov3_decoder_best.pt",
    "metrics.json",
    "loss_history.json",
    "perf.jsonl",
)  # of out/, what a replacement pod needs to continue
EXIT_SLOW_HOST = 3  # of train_worker.py: this machine trains much slower than a healthy one with its GPU
GRACE_SECONDS = 1800  # the watchdog and the pod's own timer wait this long after the hours of the run
MAX_CPUS = 24  # loader processes: more only cost memory, a 4090 trains at 150-200 samples/s
PREDICT_PIPELINE = ("__init__.py", "base.py", "layout.py", "tile.py")  # of pipeline/: what predictions/ reads of the dataset
PREDICT_SKIPPED = ("cli.py", "image.py", "__main__.py")  # of predictions/: the command line tools
STAGE_SCRIPTS = (
    "train_worker.py",
    "sweep_worker.py",
    "predict_worker.py",
    "score_worker.py",
    "upload_worker.py",
    "sweep.py",
)  # sweep.py: what sweep_worker.py imports


class Pinned(NamedTuple):
    """The commits a model records: the code it is trained with, the dataset's tag and the context's main as they are at the start."""

    code: str
    dataset: str
    context: str | None


def die(message: str) -> NoReturn:
    sys.exit(f"error: {message}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="train the building segmenter on an HF dataset on a RunPod GPU pod; flags it doesn't know are passed to train_worker.py "
        "(--revision, --epochs, --context, ...: see `python src/training/train_worker.py --help`)"
    )
    ap.add_argument(
        "dataset", nargs="?", help="HF dataset link or id in the pipeline.layout format (project_id, tile_x, tile_y, image, labels)"
    )
    ap.add_argument(
        "--name",
        help="the model's name, its folder in the model repo (v1.0-d, ...): a name the repo has is refused before anything is billed",
    )
    ap.add_argument("--description", help="what the model is, one line, for the model repo's table")
    ap.add_argument(
        "--resume-from",
        help="an earlier run (trn-..., a folder in outputs/runpod) to continue from its last finished epoch. --epochs is the total",
    )
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--reap", action="store_true", help="list the leftover pods of runs (trn-*) and delete them")
    return ap


def code_commit() -> str:
    """The commit of the code the model is trained with; a working tree with changes has none, so it is refused."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        die("the working tree has uncommitted changes: commit them first, the model records the commit it was trained with")
    return git("rev-parse", "HEAD")


def sources() -> list[job.Source]:
    """The code the job runs: the stages, hot_worker/ (again as training/hot_worker/, where predictions/ looks for the network) and what predictions/ uses."""
    return [
        job.Source(HERE, "", "*.py", skip=tuple(f.name for f in HERE.glob("*.py") if f.name not in STAGE_SCRIPTS)),
        job.Source(HERE / "hot_worker", "hot_worker/"),
        job.Source(HERE / "hot_worker", "training/hot_worker/"),
        job.Source(SRC / "inference", "inference/"),
        job.Source(SRC / "predictions", "predictions/", recursive=True, skip=PREDICT_SKIPPED),
        job.Source(SRC / "predictions", "predictions/", "schema.json"),
        *(job.Source(SRC / "pipeline", "pipeline/", name) for name in PREDICT_PIPELINE),
    ]


def bundle(more: Mapping[str, Path] | None = None) -> bytes:
    """The job directory as a tar; `more` has files of the repository to add, by their path in it."""
    extra = {
        "training/__init__.py": HERE / "__init__.py",
        "training/sweep.py": HERE / "sweep.py",  # what sweep_worker.py imports
        "postprocess_vector.py": SRC / "inference" / "postprocess_vector.py",
        **(more or {}),
    }
    return job.pack(job.collect(sources(), extra))


def stages(train_args: Sequence[str], name: str, scorer: str) -> list[job.Stage]:
    """The job: the training, which has to finish, then the strided sweep, predictions, scores and the upload of the predictions (about 4 GB: too much for the ssh link)."""
    return [
        job.Stage("train", "train_worker.py", train_args, required=True),
        job.Stage("sweep", "sweep_worker.py", ("out",)),
        job.Stage("predict", "predict_worker.py", ("out",)),
        job.Stage("score", "score_worker.py", ("out",), {"HOT_MODEL": name, "HOT_SCORER": scorer}),
        job.Stage("upload", "upload_worker.py", ("out",), {"HOT_MODEL": name, "HOT_PREDICTIONS_REPO": publish.PREDICTIONS_REPO}),
    ]


def worker_args(dataset: str, run: str, extra: Sequence[str], hours: float) -> list[str]:
    return [dataset, "--work", "work", "--out", "out", "--run-id", run, "--max-minutes", str(int(hours * 60 - 25)), *extra]


def machine_args(extra: Sequence[str], cpus: int, vcpus: float | None, gpu: str, config: dict[str, JSON]) -> list[str]:
    """What the worker is told about the machine, unless the caller chose: the device, the loader processes, the speed below which the machine is replaced."""
    found: list[str] = [] if "--device" in extra else ["--device", "cuda"]  # never the CPU fallback on a rented GPU
    if "--procs" not in extra:
        n = min(MAX_CPUS, max(2, min(cpus, int(vcpus or 10**6)) - 2))
        log(f"cpus for this container: {n + 2}, loader/PQ processes: {n}")
        found += ["--procs", str(n)]
    if "--min-sps" not in extra:
        sps = speed.expected_sps(gpu, config, OUTPUTS)
        if sps is None:
            log(f"no healthy speed known for {gpu} with this recipe: no slow-pod check")
        else:
            log(f"slow-pod check: replaced below {SLOW_FRAC * sps:.0f} samples/s ({SLOW_FRAC:g} x {sps:.0f})")
            found += ["--min-sps", str(round(SLOW_FRAC * sps))]
    return found


def restore_files(outdir: Path, resume_from: str | None) -> list[Path]:
    """The files of out/ a machine continues from: those of this run, else those of the run `resume_from`; empty when there is no resume.pt."""
    out = outdir / "out"
    if not (out / "resume.pt").exists() and resume_from:
        out = OUTPUTS / resume_from / "out"
        if not (out / "resume.pt").exists():
            die(f"no out/resume.pt in {out.parent}")
    files = [out / n for n in RESUME_FILES if (out / n).exists()]
    return files if any(f.name == "resume.pt" for f in files) else []


def spec() -> PodSpec:
    return PodSpec(GPUS, CLOUDS, IMAGE, POD_DISK_GB, (MIN_VCPU, 12, 8), 16, CUDA, MIN_DRIVER)


def publish_run(outdir: Path, name: str, description: str, pinned: Pinned, timeline: Timeline) -> None:
    """Build the model folder from the results and upload what the stages left: the model, the manifest entry of the predictions, the scores.

    A stage that did not finish leaves its part out and says so. When the upload fails the folder stays, `uv run upload-model <folder>` tries again."""
    found = job.statuses(outdir / "out")
    for stage in (s for s in ("sweep", "predict", "score", "upload") if found.get(s) != 0):
        log(f"stage {stage} did not finish (status {found.get(stage, 'never ran')}): what needs it is not published")
    seconds, cost, price, gpu = publish.bill(timeline.events)
    vcpus = 0  # of the last pod
    for event in timeline.events:
        v = event.get("vcpu")
        if event["event"] == "pod_created" and isinstance(v, int | float):
            vcpus = int(v)
    folder = outdir / name
    publish.build(
        outdir / "out",
        folder,
        publish.Launch(name, description, pinned.code, pinned.dataset, pinned.context, gpu, price, seconds, cost, vcpus),
    )
    log(f"model folder: {folder}")
    publish.upload(folder)
    if found.get("upload") == 0 and (outdir / "out" / "prediction.json").exists():
        publish.add_prediction_entry(
            name, outdir / "out" / "prediction.json"
        )  # after the model: the entry names its commit in the model repo
    metrics = outdir / "out" / "metrics.tar"
    if found.get("score") == 0 and metrics.exists():
        with tarfile.open(metrics) as tar:
            tar.extractall(outdir / "metrics", filter="data")
        publish.upload_metrics(name, outdir / "metrics")


def on_signal(number: int, _: FrameType | None) -> NoReturn:
    raise SystemExit(128 + number)


def rent(
    run: str,
    outdir: Path,
    budget: Budget,
    bundle_tar: bytes,
    token: str,
    script_for: Callable[[Attempt], str],
    restore_from: Callable[[], Sequence[Path]],
    pod: PodSpec | None = None,
) -> tuple[Result, Timeline]:
    """Run a job on a pod: rented, followed, collected and given back whatever happens (`orchestrate.execute`), with the watchdog that gives it back if this process dies.
    `script_for` makes the shell script of an attempt on a machine, `restore_from` has the files a replacement machine goes on from; `pod` is what to ask RunPod for (`spec()` by default)."""
    outdir.mkdir(parents=True, exist_ok=True)
    runpod = RunPod(api_key())
    price, stock = runpod.lowest_price(GPUS[0], CLOUDS[0] == "SECURE")
    log(f"RunPod: {GPUS[0]}, {CLOUDS[0].lower()} cloud, from ${price}/h, stock {stock}")
    hours = budget.hours(price)
    log(f"run {run}: limit {hours:.1f} h = at most ~${hours * (price or 0):.0f} of the ${budget.dollars:.0f} budget")
    keydir = tempfile.mkdtemp(prefix="trn-key-")
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{keydir}/key", "-C", run], check=True)
    timeline = Timeline()
    cloud = RunPodCloud(runpod, run, pod or spec(), budget, keydir, timeline)
    plan = Plan(
        run, outdir, bundle_tar, f"HF_TOKEN={token}\nHF_HUB_DISABLE_TELEMETRY=1\n", script_for, restore_from,
        budget, slow_exit=EXIT_SLOW_HOST, price=price,
    )  # fmt: skip
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)
    with (outdir / "watchdog.log").open("w") as watch_log:
        subprocess.Popen(
            [sys.executable, __file__, "--watchdog", run, str(os.getpid()), str(time.time() + hours * 3600 + GRACE_SECONDS)],
            start_new_session=True, stdin=subprocess.DEVNULL, stdout=watch_log, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        result = execute(cloud, plan, timeline)
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        write_timeline(plan, timeline, {"gpu_requested": ",".join(GPUS), "clouds": list(CLOUDS), "price_per_hr": num(price)})
    log(f"outputs: {outdir}")
    return result, timeline


def run_job(args: argparse.Namespace, extra: list[str], config: Config, pinned: Pinned, run: str, dataset: str, token: str) -> Result:
    outdir = OUTPUTS / run
    plain: dict[str, JSON] = {**dataclasses.asdict(config), "encoder": ENCODER}

    def script_for(attempt: Attempt) -> str:
        machine = attempt.machine
        train = [
            *worker_args(dataset, run, extra, attempt.hours_left),
            *(["--resume"] if attempt.resuming else []),
            *machine_args(extra, machine.cpus(), machine.vcpus, machine.gpu, plain),
        ]
        return job.render(stages(train, args.name, pinned.code))

    result, timeline = rent(
        run, outdir, Budget(MAX_HOURS, BUDGET), bundle(), token, script_for, lambda: restore_files(outdir, args.resume_from)
    )
    if result.code == 0:
        publish_run(outdir, args.name, args.description, pinned, timeline)
        unfinished = job.failed(stages([], args.name, pinned.code), job.statuses(outdir / "out"))
        if unfinished:
            return Result(4, result.machines)
    return result


def main() -> None:
    if sys.argv[1:2] == ["--watchdog"]:
        run, parent, deadline = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
        return watchdog(RunPod(api_key()), run, OUTPUTS / run / "state", parent, deadline)
    ap = parser()
    args, extra = ap.parse_known_args()
    if args.reap:
        return reap(RunPod(api_key()))
    if not args.dataset or not args.name or not args.description:
        ap.error("dataset, --name and --description are required")
    dataset = dataset_id(args.dataset)
    run = f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    token = "<token>" if args.dry_run else hf_token()
    config = parse_args(
        worker_args(dataset, run, extra, MAX_HOURS)
    )  # the worker's own parser: a flag it does not know stops the launcher here, not on the pod after billing has started
    if not config.revision:
        die("--revision is required: the dataset tag the model is trained on, which is recorded with it")
    if not re.fullmatch(r"[\w.-]+", args.name):
        die(f"{args.name!r} is not a folder name: letters, digits, . _ -")
    if args.dry_run:
        pods = spec()
        log(
            "dry run, the first try (then each GPU type in order, with fewer vCPUs, in the next cloud): "
            + json.dumps(pods.body(run, "<per-run key>", pods.clouds[0], pods.gpus[0], pods.min_vcpus[0]))
        )
        log("script:\n" + job.render(stages(worker_args(dataset, run, extra, MAX_HOURS), args.name, "<commit>")))
        return
    pinned = Pinned(
        code_commit(),
        *check_hf(dataset, token, config.revision, config.context, args.name),
    )
    left = RunPod(api_key()).leftovers()
    if left:
        log(f"WARNING: pods already running: {[p['name'] for p in left]}  (billing! `uv run train-model --reap` deletes them)")
    sys.exit(run_job(args, extra, config, pinned, run, dataset, token).code)


if __name__ == "__main__":
    main()
