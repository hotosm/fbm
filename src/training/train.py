# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# one command: uv run train-hot <hf-dataset-link> [--out-repo <user/repo>]   trains the building segmenter's decoder (train_worker.py, the v0.4.1-lr-wide recipe unless flags change it, see hot_worker/config.py) on a dataset in the pipeline.layout format on a RunPod GPU pod (or here with --local) and always deletes the pod
# stdlib only: the pod is created over RunPod's REST API (key in $RUNPOD_API_KEY or ~/.config/runpod/api_key) and the job runs over ssh with a key made for the run
# flow: preflight (cheap, before any billing) -> pod -> ship train_worker.py + the HF token -> run it, stream the log with a running cost, copy the results after every epoch -> pull results -> delete the pod. the worker pushes the checkpoints to --out-repo itself
# what stops a forgotten pod, outermost last:
#   1. try/finally here, with SIGTERM/SIGHUP turned into exceptions so a kill and a closed terminal still tear down; ^C is ignored while tearing down
#   2. a detached watchdog process (own session) that tears the run down if this process dies without cleaning up (kill -9) or --max-hours (+ grace) passes. it does not survive the laptop being off
#   3. a timer on the pod itself (runpodctl remove pod) that fires after --max-hours (+ grace), for the case that this process and its watchdog are both gone
#   4. `uv run train-hot --reap` lists / deletes leftover pods by name; every run also warns at start if there are any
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
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

from training.hot_worker.config import ENCODERS, Config, parse_args

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"  # gitignored; a run lands in outputs/<runpod|local>/<run>
PREFIX = "trn-"

ap = argparse.ArgumentParser(description="train the building segmenter on an HF dataset on a RunPod GPU pod; flags it doesn't know are passed to train_worker.py (--revision, --train-split, --epochs, --context, --no-ignore, ...: see `python src/training/train_worker.py --help`)")
ap.add_argument("dataset", nargs="?", help="HF dataset link or id in the pipeline.layout format (project_id, tile_x, tile_y, image, labels)")
ap.add_argument("--out-repo", default=os.environ.get("OUT_REPO"), help="HF repo for the results (created private); results land in runs/<run>/. env OUT_REPO")
ap.add_argument("--max-hours", type=float, default=8, help="hard limit on the pod's lifetime: the worker stops itself ~25 min before, the watchdog deletes the pod at it (+30 min grace)")
ap.add_argument("--local", action="store_true", help="run the worker on this machine instead of a pod: same job directory, arguments and log, nothing billed; the device defaults to mps on a Mac. --out-repo is optional then (results stay in outputs/local/<run>/job/out)")
ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090,NVIDIA GeForce RTX 3090,NVIDIA RTX A5000,NVIDIA RTX A6000,NVIDIA A40,NVIDIA L40S", help="RunPod GPU type ids, comma separated, tried in this order"); ap.add_argument("--cloud", default="COMMUNITY", choices=["SECURE", "COMMUNITY"], help="RunPod cloud; community is about 2.5x cheaper, secure steadier. a pod that is slow or disappears is replaced and the job resumes from its last finished epoch")
ap.add_argument("--fallback-secure", action=argparse.BooleanOptionalAction, default=True, help="RunPod: when the community cloud has none of the GPUs, take them on the secure cloud (about 2.5x the price)")
ap.add_argument("--slow-frac", type=float, default=.4, help="RunPod: replace a pod that trains slower than this part of the samples/s a healthy one reaches with its GPU and this recipe (earlier runs of the same encoder, decoder, image size and batch in outputs/runpod, else the measured table for the narrow decoder); no check when neither is known. 0 = no check; --min-sps N sets the floor itself")
ap.add_argument("--min-vcpu", type=int, default=16, help="RunPod: vCPUs per GPU wanted; the targets are computed on the CPU in the loader workers. 12 and 8 are tried when nothing has that many"); ap.add_argument("--budget", type=float, default=10, help="RunPod: dollars the pod may cost; the job is stopped before that (pod price x time, setup included)")
ap.add_argument("--runpod-image", default="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"); ap.add_argument("--pod-disk-gb", type=int, default=60)
ap.add_argument("--runpod", action="store_true", help=argparse.SUPPRESS)  # RunPod is the default now; kept so old command lines are not passed on to the worker, which would stop on it after the pod is already billing
ap.add_argument("--resume-from", help="RunPod: an earlier run (trn-..., a folder in outputs/runpod) to continue from its last finished epoch: its out/resume.pt is copied to the pod. --epochs is the total, not the epochs added")
ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
ap.add_argument("--reap", action="store_true", help="list the leftover pods of runs (trn-*) and delete them")
ap.add_argument("--watchdog", help=argparse.SUPPRESS); ap.add_argument("--parent", type=int, help=argparse.SUPPRESS); ap.add_argument("--deadline", type=float, help=argparse.SUPPRESS)

def log(*a): print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)
def die(msg) -> NoReturn: sys.exit(f"error: {msg}")

# ---- huggingface (stdlib http, only talks to huggingface.co / datasets-server) ----
def hf_token():
    if os.environ.get("HF_TOKEN"): return os.environ["HF_TOKEN"].strip()
    for f in (Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "token",):
        if f.exists(): return f.read_text().strip()
    die("no HF token: set HF_TOKEN or run `hf auth login` (needs read on the dataset + the gated DINOv3 licence + write on --out-repo)")

def hf_get(url, token, method="GET"):
    r = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(r, timeout=30) as f: return f.status, f.read()

def dataset_id(link):
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co/)?(?:datasets/)?([\w.-]+/[\w.-]+?)(?:/.*)?$", link.strip())
    if not m: die(f"can't read a dataset id from {link!r}")
    return m.group(1)

def preflight_hf(ds, token, cfg: Config):
    try: _, b = hf_get("https://huggingface.co/api/whoami-v2", token); who = json.loads(b)
    except urllib.error.HTTPError as e: die(f"HF token rejected ({e.code})")
    vit = ENCODERS[cfg.encoder][0]  # gated: the token's account must have accepted the licence
    log(f"HF: token of {who.get('name')} ({who.get('auth', {}).get('accessToken', {}).get('displayName', 'unnamed token')})")
    hub = [s for s in [ds, *(cfg.context or "").split(",")] if s and not Path(s).is_dir()]  # a folder is only read by --local
    for what, url in (*((f"dataset {s}", f"https://huggingface.co/api/datasets/{s}" + (f"/revision/{cfg.revision}" if s == ds and cfg.revision else "")) for s in hub), ("DINOv3 licence", f"https://huggingface.co/{vit}/resolve/main/config.json")):
        try: hf_get(url, token, "HEAD" if "resolve" in url else "GET")
        except urllib.error.HTTPError as e: die(f"no access to {what} ({e.code}): " + ("accept the licence at https://huggingface.co/" + vit if "licence" in what else "check the link / token"))
    ns = (A.out_repo or "/").split("/")[0]
    if A.out_repo and ns != who.get("name") and ns not in [o.get("name") for o in who.get("orgs", [])]: log(f"WARNING: {ns} isn't {who.get('name')} or one of its orgs as far as this token shows; the final push may fail (fine-grained tokens often hide orgs)")
    if ds not in hub: return
    try:  # best effort: catch wrong column names before paying for a GPU
        _, b = hf_get(f"https://datasets-server.huggingface.co/splits?dataset={ds}", token); sp = json.loads(b)["splits"]
        name = sp[0]["config"]; have = {s["split"] for s in sp if s["config"] == name}
        _, b = hf_get(f"https://datasets-server.huggingface.co/info?dataset={ds}&config={name}", token); cols = set(json.loads(b)["dataset_info"]["features"])
        want = ["project_id", "tile_x", "tile_y", "image", "labels"]  # pipeline.layout.SCHEMA
        if [c for c in want if c not in cols]: die(f"dataset columns {sorted(cols)} lack {[c for c in want if c not in cols]}: not the pipeline.layout format")
        if missing := [s for s in cfg.train_split.split("+") if s not in have]: die(f"no {missing} split (has {sorted(have)}); set --train-split")
        log(f"HF: columns ok, splits {sorted(have)}")
    except SystemExit: raise
    except Exception as e: log(f"HF: couldn't pre-check columns/splits ({type(e).__name__}); the worker will check after the download")

def out_root() -> Path: return OUTPUTS / "runpod"

def pid_alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False

def watchdog(run, parent, deadline):
    state = out_root() / run / "state"
    while True:
        if state.exists() and state.read_text().strip() == "clean": return
        why = "parent died without cleaning up" if not pid_alive(parent) else "deadline passed" if time.time() > deadline else None
        if why:
            log(f"watchdog: {why}, tearing down {run}")
            ok = rp_teardown(run); state.write_text("clean" if ok else "FAILED"); log("watchdog: " + ("done" if ok else f"COULD NOT DELETE {run}, run: uv run train-hot --reap")); return
        time.sleep(30)

# ---- reaping ----
def reap() -> None:
    pods = [p for p in rp_pods() if p["name"].startswith(PREFIX)]
    if not pods: print("nothing to reap"); return
    for p in pods: print(f"  {p['name']}  {p.get('costPerHr')}$/h  {p.get('desiredStatus')}", "  ->", "deleted" if rp_teardown(p["name"]) else "STILL THERE")

# ---- runpod (REST API, stdlib http) ----
RP = "https://rest.runpod.io/v1"
def rp_key():
    if os.environ.get("RUNPOD_API_KEY"): return os.environ["RUNPOD_API_KEY"].strip()
    f = Path("~/.config/runpod/api_key").expanduser()
    if f.exists(): return f.read_text().strip()
    die("no RunPod key: set RUNPOD_API_KEY or put it in ~/.config/runpod/api_key (chmod 600)")

def rp(method, path, body=None, timeout=60):
    """(status, parsed json or text); an HTTP error is returned, not raised. A failed connection (DNS, a timeout) is tried again for
    about 5 min and then returned as status 0, so a network blip on this machine does not end a run (one once took down two runs);
    a POST is not tried again, as its first try may have created a pod whose answer was lost"""
    r = urllib.request.Request(RP + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Authorization": f"Bearer {rp_key()}", "Content-Type": "application/json", "User-Agent": "train-hot"})  # cloudflare in front of the API refuses the default python agent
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

def rp_pods():
    code, pods = rp("GET", "/pods")
    if code != 200 or not isinstance(pods, list): raise RuntimeError(f"RunPod: listing pods failed ({code}): {pods}")
    return pods

def rp_teardown(run):
    """terminate every pod named <run>; True only if a successful listing came back without it"""
    for _ in range(8):
        try: pods = [p for p in rp_pods() if p["name"] == run]
        except Exception as e: log(f"  teardown: {e}, retrying"); time.sleep(15); continue
        if not pods: return True
        for p in pods:
            log(f"  terminating pod {p['id']}"); rp("DELETE", f"/pods/{p['id']}")
        time.sleep(5)
    return False

def rp_gql(query):
    r = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": query}).encode(), headers={"Authorization": f"Bearer {rp_key()}", "Content-Type": "application/json", "User-Agent": "train-hot"})
    with urllib.request.urlopen(r, timeout=30) as f: return json.loads(f.read())["data"]

# ---- ssh ----
class Box:
    def __init__(self, host: str, keydir: str, user: str = "root", port: int = 22, home: str = "/root") -> None:
        self.host, self.user, self.port, self.home = host, user, port, home
        # IdentitiesOnly: the agent's other keys would use up the server's authentication attempts; key + known_hosts are per run
        self.o = ["-i", f"{keydir}/key", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no", "-o", f"UserKnownHostsFile={keydir}/known", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                  "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR"]
    def ssh(self, cmd, input=None, timeout=90, text=True) -> subprocess.CompletedProcess[Any]:
        try: return subprocess.run(["ssh", "-p", str(self.port), *self.o, f"{self.user}@{self.host}", cmd], input=input, capture_output=True, text=text, timeout=timeout)
        except subprocess.TimeoutExpired: return subprocess.CompletedProcess(cmd, 124, "" if text else b"", "timeout")
    def put(self, src, dst): return subprocess.run(["scp", "-P", str(self.port), *self.o, str(src), f"{self.user}@{self.host}:{dst}"], capture_output=True, text=True, timeout=300)
    def fetch(self, dst) -> bool:
        """copy the results that changed since the last fetch (by size and time), small and resume files first, one file at a time with a
        timeout from its size, each through a temporary name; True when everything is copied. all of out/ at once outgrew any fixed
        timeout: it grows by about 60 MB an epoch (ViT-L) and a slow host sends 0.3 MB/s, so the last epochs and the sweep were lost"""
        r = self.ssh(f"cd {self.home}/job && find out -maxdepth 1 -type f -printf '%p %s %T@\\n'; stat -c 'run.log %s %Y' run.log 2>/dev/null", timeout=60)
        if r.returncode or not r.stdout.strip(): log(f"  couldn't list the results on the pod ({r.returncode})"); return False
        state = Path(dst) / ".fetched.json"; seen = json.loads(state.read_text()) if state.exists() else {}
        todo = []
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

def fmt_cost(t0): return f"${(time.time() - t0) / 3600 * A.price:.2f} ({(time.time() - t0) / 60:.0f} min)"

def pack_job() -> bytes:
    """The worker as a tar to unpack into the job directory: train_worker.py, hot_worker/, the watershed behind the panoptic quality
    and the loss weights of the projects."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        tar.add(HERE / "train_worker.py", arcname="train_worker.py")
        tar.add(HERE.parent / "inference" / "postprocess_vector.py", arcname="postprocess_vector.py")
        tar.add(HERE / "project_weights.json", arcname="project_weights.json")
        for f in sorted((HERE / "hot_worker").glob("*.py")): tar.add(f, arcname=f"hot_worker/{f.name}")
    return buf.getvalue()

def run_local(run, wargs, tok):
    """the same job as on a pod (a job/ directory with the worker and postprocess_vector.py, the arguments, run.log, out/), run here with uv instead of over ssh"""
    job = OUTPUTS / "local" / run / "job"; job.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(pack_job())) as tar: tar.extractall(job, filter="data")
    if "--device" not in EXTRA and sys.platform == "darwin": wargs = [*wargs, "--device", "mps"]
    cmd = [*(["caffeinate", "-i"] if sys.platform == "darwin" else []), "uv", "run", "--python", "3.12", "train_worker.py", *wargs]  # caffeinate: no idle sleep while it trains
    log(f"run {run} locally in {job}: {shlex.join(cmd)}")
    if A.dry_run: return 0
    p = subprocess.Popen(cmd, cwd=job, env={**os.environ, "HF_TOKEN": tok, "HF_HUB_DISABLE_TELEMETRY": "1", "UV_NO_PROGRESS": "1"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    try:
        with open(job / "run.log", "w") as f:
            for line in p.stdout or []: f.write(line); f.flush(); print(line, end="", flush=True)
        code = p.wait()
    except BaseException:
        p.terminate(); p.wait(); raise
    log(f"worker exited with {code}; results in {job / 'out'}")
    sys.exit(code)

def run_job(box, keydir, wargs, tok, t0, hours, outdir=None, alive=None):
    """ship the worker to ~/job on the machine, start it and stream its log; the worker's exit code. outdir: the results are copied there after every finished epoch; alive: tells if the machine still exists"""
    run_sh = ("#!/bin/bash\ncd ~/job\nset -a; . ./.env; set +a\nexport UV_NO_PROGRESS=1\n"
              f"uv run --python 3.12 train_worker.py {shlex.join(wargs)} > run.log 2>&1\necho $? > exit_code\n")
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

def box_cpus(box):
    """the CPUs this container may use: a pod shows the whole host's cores in nproc, but its cgroup quota is what it gets"""
    out = box.ssh("cat /sys/fs/cgroup/cpu.max 2>/dev/null; nproc").stdout.split()
    try:
        if out and out[0] != "max": return max(1, int(-(-int(out[0]) // int(out[1]))))
    except (ValueError, IndexError): pass
    return int(out[-1]) if out else 4

def device_args(): return [] if "--device" in EXTRA else ["--device", "cuda"]  # never the CPU fallback on a rented GPU

def procs_args(box, allocated=None):  # --procs for the worker, unless the caller chose; allocated: the vCPUs the provider says the pod has, which cgroups on a shared host often don't show
    if "--procs" in EXTRA: return []
    n = min(24, max(2, min(box_cpus(box), int(allocated or 10**6)) - 2))  # 24: more processes only cost memory, a 4090 trains at 150-200 samples/s
    log(f"cpus for this container: {n + 2}, loader/PQ processes: {n}"); return ["--procs", str(n)]

EVENTS = []  # (what, seconds since the start of the run, details), written to timeline.json next to the results
def mark(what, **kw): EVENTS.append({"event": what, "t": round(time.time() - T_RUN, 1), **kw})
T_RUN = time.time()

EXIT_SLOW_HOST = 3  # of train_worker.py: this machine trains much slower than a healthy one with its GPU
MAX_PODS = 3  # pods one run may use: a slow or vanished one is replaced, and the job goes on from the last finished epoch
HEALTHY_SPS = {"NVIDIA GeForce RTX 3090": 149, "NVIDIA GeForce RTX 4090": 229, "NVIDIA GeForce RTX 5090": 300}  # training samples/s of healthy pods with HEALTHY_RECIPE (2026-10-12). a bad host once trained at 0.3x; the windows cost the loader about twice what a tile did, so a healthy pod with few CPUs can be slower than the GPU is
RECIPE_DEFAULTS = {"vit_size": 0, "taps": "", "token_pool": -1, "decoder_trunk": 2, "decoder_fusion": "blocks", "decoder_conv": "full", "decoder_norm": "gn",
                   "decoder_act": "gelu", "decoder_convs": 2, "decoder_out": "full"}  # the architecture knobs older config.jsons don't have, at what they were then
HEALTHY_RECIPE = ("vits16", 128, 1, 512, 32, *RECIPE_DEFAULTS.values())  # what HEALTHY_SPS was measured with: the narrow decoder. the wide trunk (--decoder-hidden 256) trains at about half of it, so the table alone replaced healthy pods
def recipe(cfg: dict) -> tuple:  # what decides samples/s on a given GPU
    return (*(cfg.get(k) for k in ("encoder", "decoder_hidden", "decoder_fine", "img_size", "batch_size")), *(cfg.get(k, d) for k, d in RECIPE_DEFAULTS.items()))

def expected_sps(gpu: str) -> float | None:
    """samples/s of a healthy pod with this GPU on this run's recipe: the median over earlier runs of it on that GPU (their out/perf.jsonl), else HEALTHY_SPS when the recipe is the one it was measured with; None when unknown"""
    seen = []
    for out in out_root().glob(f"{PREFIX}*/out"):
        try:
            if json.loads((out / "system.json").read_text()).get("gpu") != gpu or recipe(json.loads((out / "config.json").read_text())) != recipe(CFG): continue
            sps = [p["samples_per_s"] for p in map(json.loads, (out / "perf.jsonl").read_text().splitlines()) if p.get("kind") == "train" and p.get("samples_per_s")]
        except (OSError, ValueError, KeyError): continue
        if len(sps) >= 10: seen.append(statistics.median(sps))  # a slow host is stopped at its 3rd window, so it doesn't count
    if seen: return statistics.median(seen)
    return HEALTHY_SPS.get(gpu) if recipe(CFG) == HEALTHY_RECIPE else None

def min_sps_args(gpu: str) -> list[str]:
    if "--min-sps" in EXTRA or not A.slow_frac: return []
    sps = expected_sps(gpu)
    if sps is None: log(f"no healthy speed known for {gpu} with this recipe: no slow-pod check"); return []
    log(f"slow-pod check: replaced below {A.slow_frac * sps:.0f} samples/s ({A.slow_frac:g} x {sps:.0f})"); return ["--min-sps", str(round(A.slow_frac * sps))]
RESUME_FILES = ("resume.pt", "dinov3_decoder_best.pt", "metrics.json", "loss_history.json", "perf.jsonl")  # of out/, what a replacement pod needs to continue
class PodLost(Exception): pass

def hours_for(price): return min(A.max_hours, A.budget / price - .25) if price else A.max_hours

def pod_alive(pid):  # False only when RunPod says the pod is gone; an API hiccup is not
    code, pod = rp("GET", f"/pods/{pid}")
    return not (code == 404 or (isinstance(pod, dict) and pod.get("desiredStatus") not in (None, "RUNNING")))

def start_pod(body):
    """a pod with an ssh port, in the community cloud if asked, else or then in the secure one; one that gets no port in 6 min is deleted and replaced (up to three times). sets A.price"""
    for cloud in ([A.cloud, "SECURE", "SECURE"] if A.fallback_secure and A.cloud == "COMMUNITY" else [A.cloud] * 3):
        status = 0
        for vcpu in [v for v in (A.min_vcpu, 12, 8) if v <= A.min_vcpu]:
            status, pod = rp("POST", "/pods", {**body, "cloudType": cloud, "minVCPUPerGPU": vcpu}, timeout=300)
            if status in (200, 201) or "available" not in str(pod): break
            log(f"  no {cloud.lower()} instance of these GPUs with {vcpu} vCPU per GPU")
        if status not in (200, 201) or not isinstance(pod, dict):
            if "available" in str(pod): continue
            raise RuntimeError(f"RunPod refused the pod ({status}): {pod}")
        pid, A.price = pod["id"], float(pod.get("costPerHr") or A.price)
        if hours_for(A.price) < .5: raise RuntimeError(f"${A.price}/h leaves under 30 min of the ${A.budget:.0f} budget")
        mark("pod_created", pod=pid, cloud=cloud, cost_per_hr=A.price, vcpu=pod.get("vcpuCount"), ram_gb=pod.get("memoryInGb"))
        log(f"pod {pid}: {cloud.lower()} ${A.price}/h, {pod.get('vcpuCount')} vCPU, {pod.get('memoryInGb')} GB RAM, limit now {hours_for(A.price):.1f} h")
        for _ in range(36):  # 6 min: the image is pulled first, and some hosts never finish
            _, pod = rp("GET", f"/pods/{pid}")
            if isinstance(pod, dict) and pod.get("publicIp") and (pod.get("portMappings") or {}).get("22"): return pod
            time.sleep(10)
        log(f"  pod {pid} got no ssh port in 6 min, replacing it"); mark("pod_replaced", pod=pid); rp("DELETE", f"/pods/{pid}")
    raise RuntimeError("no pod with an ssh port could be started")

def connect(pod, keydir, hours):
    """ssh into the pod, set its self-delete timer, make sure uv is there; (box, gpu name)"""
    ip, port = pod["publicIp"], int(pod["portMappings"]["22"]); log(f"pod up at {ip}:{port} after {fmt_cost(T_RUN)}"); mark("pod_ready")
    box = Box(ip, keydir, port=port)
    for _ in range(60):
        if box.ssh("true", timeout=30).returncode == 0: break
        time.sleep(10)
    else: raise RuntimeError("ssh never came up")
    gpu_line = box.ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").stdout.strip(); log("GPU: " + gpu_line); mark("ssh_ready", gpu=gpu_line)
    if box.ssh(POD_ENV + 'command -v runpodctl >/dev/null && test -n "$RUNPOD_POD_ID" -a -n "$RUNPOD_API_KEY"').returncode == 0:  # a timer on the pod itself, for the case that this process and its watchdog die (laptop off)
        box.ssh(POD_ENV + f'setsid nohup bash -c "sleep {int(hours * 3600 + 1800)}; runpodctl remove pod $RUNPOD_POD_ID" > /dev/null 2>&1 < /dev/null &')
        log(f"pod-side timer: the pod removes itself after {hours + .5:.1f} h at the latest")
    else: log("WARNING: no runpodctl on the pod, so no pod-side timer; only this process and its watchdog delete the pod")
    r = box.ssh("command -v uv >/dev/null || pip install -q uv 2>&1 | tail -2; uv --version", timeout=300)
    if r.returncode: raise RuntimeError("couldn't install uv on the pod: " + (r.stdout + r.stderr)[-300:])
    return box, gpu_line.split(",")[0]

def restore(box, outdir):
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

def run_runpod(run, wargs_for, tok, outdir):
    """the same job on a RunPod pod: created over the REST API with a per-run ssh key, always deleted at the end (try/finally, the watchdog, or --reap). a pod that trains too slowly or disappears is replaced and the job resumes"""
    price = None; A.price = 0  # until the pod reports its own price
    try:
        gt = rp_gql('query { gpuTypes(input: {id: "%s"}) { memoryInGb lowestPrice(input: {gpuCount: 1, secureCloud: %s}) { uninterruptablePrice stockStatus } } }' % (A.gpu.split(",")[0], str(A.cloud == "SECURE").lower()))["gpuTypes"]
        lp = (gt[0].get("lowestPrice") or {}) if gt else {}; price = lp.get("uninterruptablePrice"); log(f"RunPod: {A.gpu.split(',')[0]}, {A.cloud.lower()} cloud, from ${price}/h, stock {lp.get('stockStatus')}")
    except Exception as e: log(f"RunPod: couldn't look up the price ({type(e).__name__})")
    if not A.dry_run:
        old = [p["name"] for p in rp_pods() if p["name"].startswith(PREFIX)]
        if old: log(f"WARNING: pods already running: {old}  (billing! `uv run train-hot --reap` deletes them)")
    hours = hours_for(price)
    log(f"run {run}: pod {A.gpu} x1 (>= {A.min_vcpu} vCPU if available), limit {hours:.1f} h = at most ~${hours * (price or 0):.0f} of the ${A.budget:.0f} budget")
    log(f"worker: train_worker.py {shlex.join(wargs_for(hours))}")
    outdir.mkdir(parents=True, exist_ok=True)
    keydir = tempfile.mkdtemp(prefix="trn-key-"); atexit.register(shutil.rmtree, keydir, True)
    t0, code, box = None, 1, None
    def on_signal(n, _): raise SystemExit(128 + n)
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, on_signal)
    try:
        if not A.dry_run:
            subprocess.Popen([sys.executable, __file__, "--watchdog", run, "--parent", str(os.getpid()), "--deadline", str(time.time() + hours * 3600 + 1800)],
                                  start_new_session=True, stdin=subprocess.DEVNULL, stdout=open(outdir / "watchdog.log", "w"), stderr=subprocess.STDOUT)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{keydir}/key", "-C", run], check=True)
        body = {"name": run, "imageName": A.runpod_image, "computeType": "GPU", "cloudType": A.cloud, "gpuTypeIds": A.gpu.split(","), "gpuTypePriority": "custom", "gpuCount": 1, "containerDiskInGb": A.pod_disk_gb, "volumeInGb": 0,
                "minVCPUPerGPU": A.min_vcpu, "minRAMPerGPU": 16, "ports": ["22/tcp"], "supportPublicIp": True, "allowedCudaVersions": ["12.8", "12.9", "13.0"], "env": {"PUBLIC_KEY": (Path(keydir) / "key.pub").read_text().strip()}}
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
            (outdir / "timeline.json").write_text(json.dumps({"run": run, "gpu_requested": A.gpu, "cloud": A.cloud, "price_per_hr": A.price, "events": EVENTS}, indent=1))
            (outdir / "state").write_text("clean" if ok else "FAILED")
            if not ok: log(f"!!! COULD NOT CONFIRM DELETION of {run}. Billing continues until it is gone. Run: uv run train-hot --reap  (or open the RunPod console) !!!"); code = code or 2
            else: log(f"pod {run} deleted")
        if t0: log(f"estimated cost {fmt_cost(t0)}  (${A.price}/h; actual billing may differ)")
        log(f"outputs: {outdir}")
    sys.exit(code)


def main() -> None:
    global A, EXTRA, CFG
    A, EXTRA = ap.parse_known_args()
    if A.watchdog: return watchdog(A.watchdog, A.parent, A.deadline)
    if A.reap: return reap()
    if not A.dataset: ap.error("dataset is required")
    ds = str(Path(A.dataset).resolve()) if Path(A.dataset).is_dir() else dataset_id(A.dataset)  # a folder: --local only, the job runs in its own directory
    run = f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    tok = "<token>" if A.dry_run else hf_token()
    # worker arguments: what we know + whatever the user passed that we don't parse (epochs, lr, ...)
    def wargs_for(hours: float) -> list[str]: return [ds, "--work", "work", "--out", "out", "--run-id", run, *(["--out-repo", A.out_repo] if A.out_repo else []), "--project-weights", "project_weights.json", "--max-minutes", str(int(hours * 60 - 25)), *EXTRA]
    cfg = parse_args(wargs_for(A.max_hours)); CFG = dataclasses.asdict(cfg)  # the worker's own parser: a flag it does not know stops the launcher here, not on the pod after billing has started
    if not A.dry_run: preflight_hf(ds, tok, cfg)
    if A.local: run_local(run, wargs_for(A.max_hours), tok)
    else: run_runpod(run, wargs_for, tok, out_root() / run)

if __name__ == "__main__":
    main()
