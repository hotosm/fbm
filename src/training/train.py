# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# one command: uv run train-model <hf-dataset-link> --revision <tag> --name <model> --description <text>   trains the building segmenter's decoder (train_worker.py, the v0.4.1-lr-wide recipe unless flags change it, see hot_worker/config.py) on a dataset in the pipeline.layout format on a RunPod GPU pod and always deletes the pod
# stdlib only: the pod is created over RunPod's REST API (key in $RUNPOD_API_KEY or ~/.config/runpod/api_key) and the job runs over ssh with a key made for the run
# flow: preflight (cheap, before any billing) -> pod -> ship train_worker.py + the HF token -> run it, stream the log with a running cost, copy the results after every epoch -> pull results -> delete the pod. the model folder is then built from the results and uploaded to the model repo (training/publish.py)
# what stops a forgotten pod, outermost last:
#   1. try/finally here, with SIGTERM/SIGHUP turned into exceptions so a kill and a closed terminal still tear down; ^C is ignored while tearing down
#   2. a detached watchdog process (own session) that tears the run down if this process dies without cleaning up (kill -9) or MAX_HOURS (+ grace) passes. it does not survive the laptop being off
#   3. a timer on the pod itself (runpodctl remove pod) that fires after MAX_HOURS (+ grace), for the case that this process and its watchdog are both gone
#   4. `uv run train-model --reap` lists / deletes leftover pods by name; every run also warns at start if there are any
# every pod of a run is named <run> (run = trn-YYYYmmdd-HHMMSS-xxx) so teardown / reaping is a name match
import argparse
import atexit
import dataclasses
import io
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Literal, NamedTuple, NoReturn, TypedDict, overload

from training.const import BUDGET, CLOUD, CLOUDS, CUDA, GPUS, IMAGE, MAX_HOURS, MIN_DRIVER, MIN_VCPU, POD_DISK_GB, SLOW_FRAC
from training.hot_worker import recipe as worker_recipe
from training.hot_worker.config import ENCODER, Config, parse_args
from training.publish import MODEL_REPO

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"  # gitignored; a run lands in outputs/runpod/<run>
PREFIX = "trn-"

type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]  # what json.loads returns


class Args(argparse.Namespace):  # what `ap` parses, for the type checker; price is set by run_runpod / start_pod
    dataset: str | None
    name: str
    description: str
    resume_from: str | None
    dry_run: bool
    reap: bool
    price: float

class Pinned(NamedTuple):  # the commits a model records: the code it is trained with, the dataset's tag and the context's main as they are at the start
    code: str
    dataset: str
    context: str | None

A = Args()  # filled in place by main()
EXTRA: list[str] = []  # the flags `ap` doesn't know, passed on to train_worker.py; filled by main()
CFG: dict[str, JSON] = {}  # the worker's Config as a dict; filled by main()
JOB: dict[str, str] = {'scorer': '<commit>'}  # what the pod's scoring step is told by the launcher: the commit of the code (filled by main())

ap = argparse.ArgumentParser(description="train the building segmenter on an HF dataset on a RunPod GPU pod; flags it doesn't know are passed to train_worker.py (--revision, --epochs, --context, --no-ignore, ...: see `python src/training/train_worker.py --help`)")
ap.add_argument("dataset", nargs="?", help="HF dataset link or id in the pipeline.layout format (project_id, tile_x, tile_y, image, labels)")
ap.add_argument("--name", required=True, help="the model's name, its folder in the model repo (v1.0-d, ...): a name the repo has is refused before anything is billed")
ap.add_argument("--description", required=True, help="what the model is, one line, for the model repo's table")
ap.add_argument("--resume-from", help="RunPod: an earlier run (trn-..., a folder in outputs/runpod) to continue from its last finished epoch: its out/resume.pt is copied to the pod. --epochs is the total, not the epochs added")
ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
ap.add_argument("--reap", action="store_true", help="list the leftover pods of runs (trn-*) and delete them")

def log(*a: object) -> None: print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)
def die(msg: str) -> NoReturn: sys.exit(f"error: {msg}")

def dig(obj: JSON, *path: str) -> JSON:
    """obj[path[0]][path[1]]... of parsed JSON; None where a step is missing or not an object"""
    for key in path:
        if not isinstance(obj, dict): return None
        obj = obj.get(key)
    return obj

def num(x: JSON) -> float | None: return x if isinstance(x, int | float) and not isinstance(x, bool) else None
def string(x: JSON) -> str | None: return x if isinstance(x, str) else None

# ---- huggingface (stdlib http, only talks to huggingface.co / datasets-server) ----
def hf_token() -> str:
    if os.environ.get("HF_TOKEN"): return os.environ["HF_TOKEN"].strip()
    f = Path("~/.cache/huggingface/token").expanduser()
    if f.exists(): return f.read_text().strip()
    die("no HF token: set HF_TOKEN or run `hf auth login` (needs read on the dataset + the gated DINOv3 licence + write on the model repo)")

def hf_get(url: str, token: str | None, method: str = "GET") -> tuple[int, bytes]:
    r = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(r, timeout=30) as f: return f.status, f.read()

def dataset_id(link: str) -> str:
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co/)?(?:datasets/)?([\w.-]+/[\w.-]+?)(?:/.*)?$", link.strip())
    if not m: die(f"can't read a dataset id from {link!r}")
    return m.group(1)

def preflight_hf(ds: str, token: str, cfg: Config) -> tuple[str, str | None]:
    """checks the token, the datasets, the licence and the name before anything is billed; returns the dataset's and the context's commits"""
    from training import publish
    publish.check_write_access(token)  # first: a run that cannot upload its model, scores and predictions at the end is wasted
    try: _, b = hf_get("https://huggingface.co/api/whoami-v2", token); who: JSON = json.loads(b)
    except urllib.error.HTTPError as e: die(f"HF token rejected ({e.code})")
    vit = ENCODER  # gated: the token's account must have accepted the licence
    log(f"HF: token of {dig(who, 'name')} ({dig(who, 'auth', 'accessToken', 'displayName') or 'unnamed token'})")
    hub = [s for s in [ds, *(cfg.context or "").split(",")] if s]
    shas: dict[str, str] = {}
    for s in hub:  # the dataset at its tag and the context at its main: the commits the model records
        try: _, b = hf_get(f"https://huggingface.co/api/datasets/{s}" + (f"/revision/{cfg.revision}" if s == ds else ""), token)
        except urllib.error.HTTPError as e: die(f"no access to dataset {s} ({e.code}): check the link / token")
        sha = string(dig(json.loads(b), "sha"))
        if not sha: die(f"the hub gave no commit for dataset {s}")
        shas[s] = sha
    try: hf_get(f"https://huggingface.co/{vit}/resolve/main/config.json", token, "HEAD")
    except urllib.error.HTTPError as e: die(f"no access to the DINOv3 licence ({e.code}): accept the licence at https://huggingface.co/{vit}")
    try: hf_get(f"https://huggingface.co/api/models/{MODEL_REPO}/tree/main/{A.name}", token)
    except urllib.error.HTTPError as e:
        if e.code != 404: die(f"couldn't look in the model repo ({e.code})")
    else: die(f"{MODEL_REPO} already has a model called {A.name}")
    try:  # best effort: catch wrong column names before paying for a GPU
        _, b = hf_get(f"https://datasets-server.huggingface.co/splits?dataset={ds}", token); sp = dig(json.loads(b), "splits")
        pairs = [(c, n) for s in (sp if isinstance(sp, list) else []) if isinstance(c := dig(s, "config"), str) and isinstance(n := dig(s, "split"), str)]
        name = pairs[0][0]; have = {n for c, n in pairs if c == name}
        _, b = hf_get(f"https://datasets-server.huggingface.co/info?dataset={ds}&config={name}", token); features = dig(json.loads(b), "dataset_info", "features")
        if not isinstance(features, dict): raise ValueError("no dataset_info.features")
        cols = set(features)
        want = ["project_id", "tile_x", "tile_y", "image", "labels"]  # pipeline.layout.SCHEMA
        if [c for c in want if c not in cols]: die(f"dataset columns {sorted(cols)} lack {[c for c in want if c not in cols]}: not the pipeline.layout format")
        for need in (worker_recipe.TRAIN_SPLIT, worker_recipe.VAL_SPLIT, worker_recipe.TEST_SPLIT):
            if need not in have: die(f"no {need!r} split (has {sorted(have)})")
        log(f"HF: columns ok, splits {sorted(have)}")
    except SystemExit: raise
    except Exception as e: log(f"HF: couldn't pre-check columns/splits ({type(e).__name__}); the worker will check after the download")
    return shas[ds], ",".join(shas[s] for s in hub[1:]) or None

def out_root() -> Path: return OUTPUTS / "runpod"

def pid_alive(pid: int) -> bool:
    try: os.kill(pid, 0); return True
    except OSError: return False

def watchdog(run: str, parent: int, deadline: float) -> None:
    state = out_root() / run / "state"
    while True:
        if state.exists() and state.read_text().strip() == "clean": return
        why = "parent died without cleaning up" if not pid_alive(parent) else "deadline passed" if time.time() > deadline else None
        if why:
            log(f"watchdog: {why}, tearing down {run}")
            ok = rp_teardown(run); state.write_text("clean" if ok else "FAILED"); log("watchdog: " + ("done" if ok else f"COULD NOT DELETE {run}, run: uv run train-model --reap")); return
        time.sleep(30)

# ---- reaping ----
def reap() -> None:
    pods = [p for p in rp_pods() if p["name"].startswith(PREFIX)]
    if not pods: print("nothing to reap"); return
    for p in pods: print(f"  {p['name']}  {p.get('costPerHr')}$/h  {p.get('desiredStatus')}", "  ->", "deleted" if rp_teardown(p["name"]) else "STILL THERE")

# ---- runpod (REST API, stdlib http) ----
RP = "https://rest.runpod.io/v1"
def rp_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"): return os.environ["RUNPOD_API_KEY"].strip()
    f = Path("~/.config/runpod/api_key").expanduser()
    if f.exists(): return f.read_text().strip()
    die("no RunPod key: set RUNPOD_API_KEY or put it in ~/.config/runpod/api_key (chmod 600)")

def rp(method: str, path: str, body: Mapping[str, JSON] | None = None, timeout: float = 60) -> tuple[int, JSON]:
    """(status, parsed json or text); an HTTP error is returned, not raised. A failed connection (DNS, a timeout) is tried again for
    about 5 min and then returned as status 0, so a network blip on this machine does not end a run (one once took down two runs);
    a POST is not tried again, as its first try may have created a pod whose answer was lost"""
    r = urllib.request.Request(RP + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Authorization": f"Bearer {rp_key()}", "Content-Type": "application/json", "User-Agent": "train-model"})  # cloudflare in front of the API refuses the default python agent
    raw, code = b"", 0
    for attempt in range(8):
        try:
            with urllib.request.urlopen(r, timeout=timeout) as f: raw, code = f.read(), f.status
            break
        except urllib.error.HTTPError as e: raw, code = e.read(), e.code; break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if method == "POST" or attempt == 7: return 0, f"{type(e).__name__}: {e}"
            log(f"  RunPod API unreachable ({type(e).__name__}), trying again"); time.sleep(min(10 * 2 ** attempt, 60))
    try: return code, json.loads(raw) if raw else None
    except ValueError: return code, raw.decode(errors="replace")[:300]

class Pod(TypedDict):  # the fields of a RunPod pod that are read
    id: str
    name: str
    desiredStatus: str | None
    costPerHr: float | None
    vcpuCount: float | None
    memoryInGb: float | None
    publicIp: str
    portMappings: dict[str, int]  # container port -> public port

def pod_of(raw: JSON) -> Pod:
    if not isinstance(raw, dict): raise RuntimeError(f"RunPod: a pod came back as {raw!r}")
    ports = raw.get("portMappings")
    return {"id": raw["id"] if isinstance(raw["id"], str) else die("pod id is not a string"),  # a missing id or name raises: an empty one would make teardown DELETE /pods/
            "name": raw["name"] if isinstance(raw["name"], str) else die("pod name is not a string"), "desiredStatus": string(raw.get("desiredStatus")),
            "costPerHr": num(raw.get("costPerHr")), "vcpuCount": num(raw.get("vcpuCount")), "memoryInGb": num(raw.get("memoryInGb")),
            "publicIp": string(raw.get("publicIp")) or "",
            "portMappings": {k: v for k, v in ports.items() if isinstance(v, int)} if isinstance(ports, dict) else {}}

def rp_pods() -> list[Pod]:
    code, pods = rp("GET", "/pods")
    if code != 200 or not isinstance(pods, list): raise RuntimeError(f"RunPod: listing pods failed ({code}): {pods}")
    return [pod_of(p) for p in pods]

def rp_teardown(run: str) -> bool:
    """terminate every pod named <run>; True only if a successful listing came back without it"""
    for _ in range(8):
        try: pods = [p for p in rp_pods() if p["name"] == run]
        except Exception as e: log(f"  teardown: {e}, retrying"); time.sleep(15); continue
        if not pods: return True
        for p in pods:
            log(f"  terminating pod {p['id']}"); rp("DELETE", f"/pods/{p['id']}")
        time.sleep(5)
    return False

def rp_gql(query: str) -> JSON:
    r = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": query}).encode(), headers={"Authorization": f"Bearer {rp_key()}", "Content-Type": "application/json", "User-Agent": "train-model"})
    with urllib.request.urlopen(r, timeout=30) as f: return json.loads(f.read())["data"]

# ---- ssh ----
class Box:
    def __init__(self, host: str, keydir: str, user: str = "root", port: int = 22, home: str = "/root") -> None:
        self.host, self.user, self.port, self.home = host, user, port, home
        # IdentitiesOnly: the agent's other keys would use up the server's authentication attempts; key + known_hosts are per run
        self.o: list[str] = ["-i", f"{keydir}/key", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no", "-o", f"UserKnownHostsFile={keydir}/known", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                  "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR"]
    @overload
    def ssh(self, cmd: str, input: str | None = None, timeout: float = 90, text: Literal[True] = True) -> subprocess.CompletedProcess[str]: ...
    @overload
    def ssh(self, cmd: str, input: bytes | None = None, timeout: float = 90, *, text: Literal[False]) -> subprocess.CompletedProcess[bytes]: ...
    def ssh(self, cmd: str, input: bytes | str | None = None, timeout: float = 90, text: bool = True) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        try: return subprocess.run(["ssh", "-p", str(self.port), *self.o, f"{self.user}@{self.host}", cmd], input=input, capture_output=True, text=text, timeout=timeout)
        except subprocess.TimeoutExpired:
            if text: return subprocess.CompletedProcess[str](cmd, 124, "", "timeout")
            return subprocess.CompletedProcess[bytes](cmd, 124, b"", b"timeout")
    def put(self, src: Path | str, dst: str) -> subprocess.CompletedProcess[str]: return subprocess.run(["scp", "-P", str(self.port), *self.o, str(src), f"{self.user}@{self.host}:{dst}"], capture_output=True, text=True, timeout=300)
    def fetch(self, dst: Path | str) -> bool:
        """copy the results that changed since the last fetch (by size and time), small and resume files first, one file at a time with a
        timeout from its size, each through a temporary name; True when everything is copied. all of out/ at once outgrew any fixed
        timeout: it grows by about 60 MB an epoch (ViT-L) and a slow host sends 0.3 MB/s, so the last epochs and the sweep were lost"""
        r = self.ssh(f"cd {self.home}/job && find out -maxdepth 1 -type f -printf '%p %s %T@\\n'; stat -c 'run.log %s %Y' run.log 2>/dev/null", timeout=60)
        if r.returncode or not r.stdout.strip(): log(f"  couldn't list the results on the pod ({r.returncode})"); return False
        state = Path(dst) / ".fetched.json"; seen: dict[str, str] = json.loads(state.read_text()) if state.exists() else {}
        todo: list[tuple[int, str, int, str]] = []
        for line in r.stdout.splitlines():
            name, size, stamp = line.rsplit(" ", 2)
            safe = name == "run.log" or (name.startswith("out/") and "/" not in name[4:] and name[4:] not in ("", ".", ".."))
            if safe and seen.get(name) != f"{size} {stamp}":
                rank = 0 if int(size) < 1e6 else 1 if "resume" in name else 2 if "best" in name else 3 if "last" in name else 4
                todo.append((rank, name, int(size), f"{size} {stamp}"))
        for _, name, size, stamp in sorted(todo):
            got = self.ssh(f"head -c {size} {self.home}/job/{shlex.quote(name)}", text=False, timeout=120 + size // 50_000)  # at least 50 kB/s
            if got.returncode or len(got.stdout) != size: log(f"  couldn't copy {name} from the pod ({got.returncode}); next time"); return False
            out = Path(dst) / name; out.parent.mkdir(parents=True, exist_ok=True)
            part = out.with_name(out.name + ".part"); part.write_bytes(got.stdout); part.replace(out)
            seen[name] = stamp; state.write_text(json.dumps(seen))
        return True

def fmt_cost(t0: float) -> str: return f"${(time.time() - t0) / 3600 * A.price:.2f} ({(time.time() - t0) / 60:.0f} min)"

PREDICT_PIPELINE = ("__init__.py", "base.py", "layout.py", "tile.py")  # of pipeline/: what predictions/ reads of the dataset
PREDICT_SKIPPED = ("cli.py", "image.py", "__main__.py")  # of predictions/: the command line tools

def publish_repo() -> str:
    from training import publish
    return publish.PREDICTIONS_REPO

def pack_job() -> bytes:
    """The worker as a tar to unpack into the job directory: train_worker.py, hot_worker/ and the watershed behind the panoptic quality, and for the predictions
    after the training sweep_worker.py and predict_worker.py with the packages they use (hot_worker/ again as training/hot_worker/, which is where predictions/ looks for the network)."""
    buf = io.BytesIO()
    src = HERE.parent
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(HERE / "train_worker.py", arcname="train_worker.py")
        tar.add(HERE / "sweep_worker.py", arcname="sweep_worker.py")
        tar.add(HERE / "predict_worker.py", arcname="predict_worker.py")
        tar.add(HERE / "score_worker.py", arcname="score_worker.py")
        tar.add(HERE / "upload_worker.py", arcname="upload_worker.py")
        tar.add(src / "predictions" / "schema.json", arcname="predictions/schema.json")
        tar.add(src / "inference" / "postprocess_vector.py", arcname="postprocess_vector.py")
        for f in sorted((HERE / "hot_worker").glob("*.py")): tar.add(f, arcname=f"hot_worker/{f.name}"); tar.add(f, arcname=f"training/hot_worker/{f.name}")
        tar.add(HERE / "__init__.py", arcname="training/__init__.py")
        for f in sorted((src / "inference").glob("*.py")): tar.add(f, arcname=f"inference/{f.name}")
        for name in PREDICT_PIPELINE: tar.add(src / "pipeline" / name, arcname=f"pipeline/{name}")
        for f in sorted((src / "predictions").rglob("*.py")):
            if f.name not in PREDICT_SKIPPED: tar.add(f, arcname=f"predictions/{f.relative_to(src / 'predictions')}")
    return buf.getvalue()

def run_job(box: Box, keydir: str, wargs: list[str], tok: str, t0: float, hours: float, outdir: Path | None = None, alive: Callable[[], bool] | None = None) -> int:
    """ship the worker to ~/job on the machine, start it and stream its log; the worker's exit code. outdir: the results are copied there after every finished epoch; alive: tells if the machine still exists"""
    run_sh = ("#!/bin/bash\ncd ~/job\nset -a; . ./.env; set +a\nexport UV_NO_PROGRESS=1\n"
              f"uv run --python 3.12 train_worker.py {shlex.join(wargs)} > run.log 2>&1\ncode=$?\n"
              # after a training that went well, the strided predictions of the model; a failure of them does not fail the run (the weights are worth more)
              f"if [ $code -eq 0 ]; then uv run --python 3.12 sweep_worker.py out >> run.log 2>&1 || echo 'strided sweep failed' >> run.log;"
              f" uv run --python 3.12 predict_worker.py out >> run.log 2>&1 || echo 'strided predictions failed' >> run.log;"
              # and their scores on every tile of the dataset, as the metrics repo wants them (out/metrics.tar); the launcher names the model and the commit of the scorer
              f" HOT_MODEL={shlex.quote(A.name)} HOT_SCORER={shlex.quote(JOB['scorer'])} uv run --python 3.12 score_worker.py out >> run.log 2>&1 || echo 'scoring failed' >> run.log;"
              # the predictions go to the predictions repo from the pod (about 4 GB: too much for the ssh link); out/prediction.json is what the launcher adds to the manifest from
              f" HOT_MODEL={shlex.quote(A.name)} HOT_PREDICTIONS_REPO={publish_repo()} uv run --python 3.12 upload_worker.py out >> run.log 2>&1 || echo 'uploading the predictions failed' >> run.log; fi\necho $code > exit_code\n")
    (Path(keydir) / "run.sh").write_text(run_sh)
    r = box.ssh("mkdir -p ~/job && tar xf - -C ~/job", input=pack_job(), text=False, timeout=300); assert r.returncode == 0, f"copying the worker to the machine failed: {r.stderr[-200:]!r}"
    assert box.put(Path(keydir) / "run.sh", "job/").returncode == 0, "scp failed"
    # the token goes over ssh into a 0600 file, not into the arguments of the pod create call
    r = box.ssh("umask 077; cat > ~/job/.env", input=f"HF_TOKEN={tok}\nHF_HUB_DISABLE_TELEMETRY=1\n"); assert r.returncode == 0, f"writing .env failed ({r.returncode}): {r.stderr[-200:]}"
    r = box.ssh("(cd ~/job && exec setsid nohup bash run.sh) > /dev/null 2>&1 < /dev/null &")  # the redirect is on the whole backgrounded list, or ssh waits for it to end
    assert r.returncode == 0, f"starting the job failed ({r.returncode}): {r.stderr[-200:]}"
    log("training started; streaming log (cost is an estimate from the on-demand price)")
    off, last_ok, last_cost = 0, time.time(), 0
    while True:
        r = box.ssh(f"cd ~/job; tail -c +{off + 1} run.log 2>/dev/null | head -c 200000; echo; echo @@EXIT:$(cat exit_code 2>/dev/null)", timeout=60, text=False)
        if r.returncode == 0 and b"@@EXIT:" in r.stdout:
            last_ok = time.time(); body, _, ex = r.stdout.rpartition(b"@@EXIT:"); body = body[:-1]  # the lone newline of the `echo`
            off += len(body)
            if body.strip(): print(body.decode(errors="replace").rstrip("\n"), flush=True)
            if outdir and b"] saved epoch" in body: box.fetch(outdir)  # the worker has written its resume files; a lost machine costs one epoch at most
            if ex.strip():
                code = int(ex.strip()); log(f"worker exited with {code}"); return code
        elif alive and time.time() - last_ok > 120 and not alive(): raise PodLost("the machine no longer exists")
        elif time.time() - last_ok > 1800: raise RuntimeError("lost ssh to the pod for 30 min")
        if time.time() - last_cost > 300: log(f"--- running {fmt_cost(t0)} ---"); last_cost = time.time()
        if time.time() - t0 > hours * 3600: raise RuntimeError(f"the {hours:.1f} h limit reached")
        time.sleep(20)

POD_ENV = "eval \"$(tr '\\0' '\\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed \"s/^\\([^=]*\\)=\\(.*\\)$/export \\1='\\2'/\")\"; "  # ssh sessions on a pod don't inherit the container's environment

def box_cpus(box: Box) -> int:
    """the CPUs this container may use: a pod shows the whole host's cores in nproc, but its cgroup quota is what it gets"""
    out = box.ssh("cat /sys/fs/cgroup/cpu.max 2>/dev/null; nproc").stdout.split()
    try:
        if out and out[0] != "max": return max(1, int(-(-int(out[0]) // int(out[1]))))
    except (ValueError, IndexError): pass
    return int(out[-1]) if out else 4

def device_args() -> list[str]: return [] if "--device" in EXTRA else ["--device", "cuda"]  # never the CPU fallback on a rented GPU

def procs_args(box: Box, allocated: float | None = None) -> list[str]:  # --procs for the worker, unless the caller chose; allocated: the vCPUs the provider says the pod has, which cgroups on a shared host often don't show
    if "--procs" in EXTRA: return []
    n = min(24, max(2, min(box_cpus(box), int(allocated or 10**6)) - 2))  # 24: more processes only cost memory, a 4090 trains at 150-200 samples/s
    log(f"cpus for this container: {n + 2}, loader/PQ processes: {n}"); return ["--procs", str(n)]

EVENTS: list[dict[str, JSON]] = []  # (what, seconds since the start of the run, details), written to timeline.json next to the results
def mark(what: str, **kw: JSON) -> None: EVENTS.append({"event": what, "t": round(time.time() - T_RUN, 1), **kw})
T_RUN = time.time()

EXIT_SLOW_HOST = 3  # of train_worker.py: this machine trains much slower than a healthy one with its GPU
MAX_PODS = 3  # pods one run may use: a slow or vanished one is replaced, and the job goes on from the last finished epoch
HEALTHY_SPS: dict[str, int] = {"NVIDIA GeForce RTX 3090": 149, "NVIDIA GeForce RTX 4090": 229, "NVIDIA GeForce RTX 5090": 300}  # training samples/s of healthy pods with HEALTHY_RECIPE (2026-10-12). a bad host once trained at 0.3x; the windows cost the loader about twice what a tile did, so a healthy pod with few CPUs can be slower than the GPU is
RECIPE_DEFAULTS: dict[str, int | str] = {"vit_size": 0, "taps": "", "token_pool": -1, "decoder_trunk": 2, "decoder_fusion": "blocks", "decoder_conv": "full", "decoder_norm": "gn",
                   "decoder_act": "gelu", "decoder_convs": 2, "decoder_out": "full"}  # the architecture knobs older config.jsons don't have, at what they were then
HEALTHY_RECIPE = ("vits16", 128, 1, 512, 32, *RECIPE_DEFAULTS.values())  # what HEALTHY_SPS was measured with: the narrow decoder. the wide trunk (a decoder hidden of 256) trains at about half of it, so the table alone replaced healthy pods
def recipe(cfg: Mapping[str, JSON]) -> tuple[JSON, ...]:  # what decides samples/s on a given GPU
    defaults: dict[str, JSON] = {"encoder": "vits16", "decoder_hidden": worker_recipe.DECODER_HIDDEN, "decoder_fine": worker_recipe.DECODER_FINE, "img_size": None, "batch_size": None}  # a run since v1.0 has no config.json key for the first three: they are in worker_recipe
    return (*(cfg.get(k, d) for k, d in defaults.items()), *(cfg.get(k, d) for k, d in RECIPE_DEFAULTS.items()))

def expected_sps(gpu: str) -> float | None:
    """samples/s of a healthy pod with this GPU on this run's recipe: the median over earlier runs of it on that GPU (their out/perf.jsonl), else HEALTHY_SPS when the recipe is the one it was measured with; None when unknown"""
    seen: list[float] = []
    for out in out_root().glob(f"{PREFIX}*/out"):
        try:
            if json.loads((out / "system.json").read_text()).get("gpu") != gpu or recipe(json.loads((out / "config.json").read_text())) != recipe(CFG): continue
            sps = [p["samples_per_s"] for p in map(json.loads, (out / "perf.jsonl").read_text().splitlines()) if p.get("kind") == "train" and p.get("samples_per_s")]
        except (OSError, ValueError, KeyError): continue
        if len(sps) >= 10: seen.append(statistics.median(sps))  # a slow host is stopped at its 3rd window, so it doesn't count
    if seen: return statistics.median(seen)
    return HEALTHY_SPS.get(gpu) if recipe(CFG) == HEALTHY_RECIPE else None

def min_sps_args(gpu: str) -> list[str]:
    if "--min-sps" in EXTRA: return []
    sps = expected_sps(gpu)
    if sps is None: log(f"no healthy speed known for {gpu} with this recipe: no slow-pod check"); return []
    log(f"slow-pod check: replaced below {SLOW_FRAC * sps:.0f} samples/s ({SLOW_FRAC:g} x {sps:.0f})"); return ["--min-sps", str(round(SLOW_FRAC * sps))]
RESUME_FILES = ("resume.pt", "dinov3_decoder_best.pt", "metrics.json", "loss_history.json", "perf.jsonl")  # of out/, what a replacement pod needs to continue
class PodLost(Exception): pass

def hours_for(price: float | None) -> float: return min(MAX_HOURS, BUDGET / price - .25) if price else MAX_HOURS

def pod_alive(pid: str) -> bool:  # False only when RunPod says the pod is gone; an API hiccup is not
    code, pod = rp("GET", f"/pods/{pid}")
    return not (code == 404 or (isinstance(pod, dict) and pod.get("desiredStatus") not in (None, "RUNNING")))

def start_pod(body: Mapping[str, JSON]) -> Pod:
    """a pod with an ssh port, in the clouds of CLOUDS (community only: the secure one costs 2.5x); one that gets no port in 6 min is deleted and replaced (up to three times). sets A.price"""
    for cloud in CLOUDS:
        status = 0
        for vcpu in (MIN_VCPU, 12, 8):
            status, reply = rp("POST", "/pods", {**body, "cloudType": cloud, "minVCPUPerGPU": vcpu}, timeout=300)
            if status in (200, 201) or "available" not in str(reply): break
            log(f"  no {cloud.lower()} instance of these GPUs with {vcpu} vCPU per GPU")
        if status not in (200, 201) or not isinstance(reply, dict):
            if "available" in str(reply): continue
            raise RuntimeError(f"RunPod refused the pod ({status}): {reply}")
        pod = pod_of(reply); pid, A.price = pod["id"], float(pod["costPerHr"] or A.price)
        if hours_for(A.price) < .5: raise RuntimeError(f"${A.price}/h leaves under 30 min of the ${BUDGET:.0f} budget")
        mark("pod_created", pod=pid, cloud=cloud, cost_per_hr=A.price, vcpu=pod["vcpuCount"], ram_gb=pod["memoryInGb"])
        log(f"pod {pid}: {cloud.lower()} ${A.price}/h, {pod['vcpuCount']} vCPU, {pod['memoryInGb']} GB RAM, limit now {hours_for(A.price):.1f} h")
        for _ in range(36):  # 6 min: the image is pulled first, and some hosts never finish
            _, got = rp("GET", f"/pods/{pid}")
            if isinstance(got, dict):
                pod = pod_of(got)
                if pod["publicIp"] and pod["portMappings"].get("22"): return pod
            time.sleep(10)
        log(f"  pod {pid} got no ssh port in 6 min, replacing it"); mark("pod_replaced", pod=pid); rp("DELETE", f"/pods/{pid}")
    raise RuntimeError("no pod with an ssh port could be started")

def connect(pod: Pod, keydir: str, hours: float) -> tuple[Box, str]:
    """ssh into the pod, set its self-delete timer, make sure uv is there; (box, gpu name)"""
    ip, port = pod["publicIp"], int(pod["portMappings"]["22"]); log(f"pod up at {ip}:{port} after {fmt_cost(T_RUN)}"); mark("pod_ready")
    box = Box(ip, keydir, port=port)
    for _ in range(60):
        if box.ssh("true", timeout=30).returncode == 0: break
        time.sleep(10)
    else: raise RuntimeError("ssh never came up")
    gpu_line = box.ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").stdout.strip(); log("GPU: " + gpu_line); mark("ssh_ready", gpu=gpu_line)
    driver = gpu_line.rsplit(",", 1)[-1].strip().split(".")[0]
    if not driver.isdigit() or int(driver) < MIN_DRIVER: raise RuntimeError(f"the pod's driver ({gpu_line}) is older than {MIN_DRIVER}, which the CUDA 12.8 wheels need: the pod is deleted, ask again")
    if box.ssh(POD_ENV + 'command -v runpodctl >/dev/null && test -n "$RUNPOD_POD_ID" -a -n "$RUNPOD_API_KEY"').returncode == 0:  # a timer on the pod itself, for the case that this process and its watchdog die (laptop off)
        box.ssh(POD_ENV + f'setsid nohup bash -c "sleep {int(hours * 3600 + 1800)}; runpodctl remove pod $RUNPOD_POD_ID" > /dev/null 2>&1 < /dev/null &')
        log(f"pod-side timer: the pod removes itself after {hours + .5:.1f} h at the latest")
    else: log("WARNING: no runpodctl on the pod, so no pod-side timer; only this process and its watchdog delete the pod")
    r = box.ssh("command -v uv >/dev/null || pip install -q uv 2>&1 | tail -2; uv --version", timeout=300)
    if r.returncode: raise RuntimeError("couldn't install uv on the pod: " + (r.stdout + r.stderr)[-300:])
    return box, gpu_line.split(",")[0]

def restore(box: Box, outdir: Path) -> bool:
    """copy the resume files an earlier pod left in outdir to this one; whether there were any"""
    if not (outdir / "out" / "resume.pt").exists() and A.resume_from:  # nothing of this run yet: start from the earlier run's last epoch
        if not (out_root() / A.resume_from / "out" / "resume.pt").exists(): raise RuntimeError(f"no out/resume.pt in {out_root() / A.resume_from}")
        outdir = out_root() / A.resume_from
    files = [f for f in (outdir / "out" / n for n in RESUME_FILES) if f.exists()]
    if not any(f.name == "resume.pt" for f in files): return False
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for f in files: t.add(f, arcname=f.name)
    r = box.ssh("mkdir -p ~/job/out && tar xf - -C ~/job/out", input=buf.getvalue(), text=False, timeout=300)
    if r.returncode: raise RuntimeError("copying the resume files to the pod failed")
    log("continuing from the last finished epoch of the earlier pod"); return True

def run_runpod(run: str, wargs_for: Callable[[float], list[str]], tok: str, outdir: Path, pinned: Pinned) -> None:
    """the same job on a RunPod pod: created over the REST API with a per-run ssh key, always deleted at the end (try/finally, the watchdog, or --reap). a pod that trains too slowly or disappears is replaced and the job resumes"""
    price: float | None = None; A.price = 0  # until the pod reports its own price
    try:
        gt = rp_gql('query { gpuTypes(input: {id: "%s"}) { memoryInGb lowestPrice(input: {gpuCount: 1, secureCloud: %s}) { uninterruptablePrice stockStatus } } }' % (GPUS[0], str(CLOUD == "SECURE").lower()))
        gt = dig(gt, "gpuTypes")
        if not isinstance(gt, list): raise KeyError("gpuTypes")
        found = dig(gt[0], "lowestPrice") if gt else None; lp: dict[str, JSON] = found if isinstance(found, dict) else {}
        price = num(lp.get("uninterruptablePrice")); log(f"RunPod: {GPUS[0]}, {CLOUD.lower()} cloud, from ${price}/h, stock {lp.get('stockStatus')}")
    except Exception as e: log(f"RunPod: couldn't look up the price ({type(e).__name__})")
    if not A.dry_run:
        old = [p["name"] for p in rp_pods() if p["name"].startswith(PREFIX)]
        if old: log(f"WARNING: pods already running: {old}  (billing! `uv run train-model --reap` deletes them)")
    hours = hours_for(price)
    log(f"run {run}: pod {GPUS[0]} x1 (>= {MIN_VCPU} vCPU if available), limit {hours:.1f} h = at most ~${hours * (price or 0):.0f} of the ${BUDGET:.0f} budget")
    log(f"worker: train_worker.py {shlex.join(wargs_for(hours))}")
    outdir.mkdir(parents=True, exist_ok=True)
    keydir = tempfile.mkdtemp(prefix="trn-key-"); atexit.register(shutil.rmtree, keydir, True)
    t0, code, box = None, 1, None
    def on_signal(n: int, _: FrameType | None) -> NoReturn: raise SystemExit(128 + n)
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, on_signal)
    try:
        if not A.dry_run:
            subprocess.Popen([sys.executable, __file__, "--watchdog", run, str(os.getpid()), str(time.time() + hours * 3600 + 1800)],
                                  start_new_session=True, stdin=subprocess.DEVNULL, stdout=open(outdir / "watchdog.log", "w"), stderr=subprocess.STDOUT)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{keydir}/key", "-C", run], check=True)
        body: dict[str, JSON] = {"name": run, "imageName": IMAGE, "computeType": "GPU", "cloudType": CLOUD, "gpuTypeIds": list(GPUS), "gpuTypePriority": "custom", "gpuCount": 1, "containerDiskInGb": POD_DISK_GB, "volumeInGb": 0,
                "minVCPUPerGPU": MIN_VCPU, "minRAMPerGPU": 16, "ports": ["22/tcp"], "supportPublicIp": True, **({"allowedCudaVersions": list(CUDA)} if CUDA else {}), "env": {"PUBLIC_KEY": (Path(keydir) / "key.pub").read_text().strip()}}
        if A.dry_run: log("dry run: POST /pods " + json.dumps({**body, "env": {"PUBLIC_KEY": "<per-run key>"}})); code = 0; return
        t0 = time.time(); log("creating the pod (billing starts when it runs)"); mark("create_pod")
        for _ in range(MAX_PODS):
            pod = start_pod(body); hours = hours_for(A.price)
            box, gpu = connect(pod, keydir, hours); mark("setup_done")
            extra = [*(["--resume"] if restore(box, outdir) else []), *min_sps_args(gpu)]
            try: code = run_job(box, keydir, [*wargs_for(max(hours - (time.time() - t0) / 3600, .5)), *extra, *device_args(), *procs_args(box, pod.get("vcpuCount"))], tok, t0, hours, outdir, alive=lambda: pod_alive(pod["id"]))
            except PodLost as e: log(f"{e}: replacing it"); mark("pod_lost", pod=pod["id"]); code = None
            if code is not None and code != EXIT_SLOW_HOST: break
            if code == EXIT_SLOW_HOST: log("this pod is slow: replacing it"); mark("pod_slow", pod=pod["id"])
            rp_teardown(run); box = None
        else: raise RuntimeError(f"{MAX_PODS} pods in a row were slow or lost")
        mark("job_done", code=code)
    except BaseException as e:
        log(f"FAILED: {type(e).__name__}: {e}"); code = code if code not in (0, None) else 1; mark("failed", error=f"{type(e).__name__}: {e}"[:300])
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(s, signal.SIG_IGN)
        if box is not None:
            log("collecting results")
            for _ in range(3):
                if box.fetch(outdir): break
        if not A.dry_run:
            log("tearing down"); ok = rp_teardown(run); mark("torn_down", ok=ok)
            (outdir / "timeline.json").write_text(json.dumps({"run": run, "gpu_requested": ",".join(GPUS), "cloud": CLOUD, "price_per_hr": A.price, "events": EVENTS}, indent=1))
            (outdir / "state").write_text("clean" if ok else "FAILED")
            if not ok: log(f"!!! COULD NOT CONFIRM DELETION of {run}. Billing continues until it is gone. Run: uv run train-model --reap  (or open the RunPod console) !!!"); code = code or 2
            else: log(f"pod {run} deleted")
        if t0: log(f"estimated cost {fmt_cost(t0)}  (${A.price}/h; actual billing may differ)")
        log(f"outputs: {outdir}")
    if code == 0 and not A.dry_run: publish_run(outdir, pinned)
    sys.exit(code)


def code_commit() -> str:
    """the commit of the code the model is trained with; a working tree with changes has none, so it is refused"""
    def git(*args: str) -> str: return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain"): die("the working tree has uncommitted changes: commit them first, the model records the commit it was trained with")
    return git("rev-parse", "HEAD")

def publish_run(outdir: Path, pinned: Pinned) -> None:
    """build the model folder from the results and upload it to the model repo; when the upload fails the folder stays, `uv run upload-model <folder>` tries again"""
    from training import publish
    seconds, cost, price, gpu = publish.bill(EVENTS)
    vcpus = 0  # of the last pod
    for e in EVENTS:
        v = e.get("vcpu")
        if e["event"] == "pod_created" and isinstance(v, int | float): vcpus = int(v)
    folder = outdir / A.name
    publish.build(outdir / "out", folder, publish.Launch(A.name, A.description, pinned.code, pinned.dataset, pinned.context, gpu, price, seconds, cost, vcpus))
    log(f"model folder: {folder}")
    metrics = outdir / "out" / "metrics.tar"
    if metrics.exists():  # the scores on every tile of the dataset, for a clone of the metrics repo: nothing uploads them
        with tarfile.open(metrics) as tar: tar.extractall(outdir / "metrics", filter="data")
        log(f"scores for the metrics repo: {outdir / 'metrics'}")
    else: log("no scores: the scoring on the pod did not finish")
    publish.upload(folder)
    if (outdir / "out" / "prediction.json").exists(): publish.add_prediction_entry(A.name, outdir / "out" / "prediction.json")  # after the model: the entry names its commit in the model repo
    else: log("no manifest entry: the predictions were not uploaded")
    if metrics.exists(): publish.upload_metrics(A.name, outdir / "metrics")

def main() -> None:
    if sys.argv[1:2] == ["--watchdog"]: return watchdog(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))  # the detached process started by run_runpod: run, parent pid, deadline
    _, extra = ap.parse_known_args(namespace=A); EXTRA.extend(extra)
    if A.reap: return reap()
    if not A.dataset: ap.error("dataset is required")
    ds = dataset_id(A.dataset)
    run = f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    tok = "<token>" if A.dry_run else hf_token()
    # worker arguments: what we know + whatever the user passed that we don't parse (epochs, ...)
    def wargs_for(hours: float) -> list[str]: return [ds, "--work", "work", "--out", "out", "--run-id", run, "--max-minutes", str(int(hours * 60 - 25)), *EXTRA]
    cfg = parse_args(wargs_for(MAX_HOURS)); CFG.update({**dataclasses.asdict(cfg), "encoder": ENCODER})  # the worker's own parser: a flag it does not know stops the launcher here, not on the pod after billing has started
    if not cfg.revision: die("--revision is required: the dataset tag the model is trained on, which is recorded with it")
    if not re.fullmatch(r"[\w.-]+", A.name): die(f"{A.name!r} is not a folder name: letters, digits, . _ -")
    pinned = Pinned("<commit>", "<dataset commit>", None) if A.dry_run else Pinned(code_commit(), *preflight_hf(ds, tok, cfg))
    JOB['scorer'] = pinned.code
    run_runpod(run, wargs_for, tok, out_root() / run, pinned)

if __name__ == "__main__":
    main()
