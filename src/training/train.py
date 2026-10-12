# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# one command: uv run train-hot <hf-dataset-link> --out-repo <user/repo>   trains the fixed asymmetric segmenter (train_worker.py) on a dataset in the pipeline.layout format on an Azure H100 and always deletes the VM
# stdlib only, drives the Azure CLI (or `nix shell nixpkgs#azure-cli -c az` when az isn't installed); you must already be logged in: az login --tenant <tenant>.onmicrosoft.com
# flow: preflight (cheap, before any billing) -> VM from a Confidential VM image (the NCC40ads H100 is a confidential-computing size) -> cloud-init installs the open NVIDIA driver and uv
#       -> ship train_worker.py + the HF token -> run it, stream the log with a running cost -> pull results -> delete everything. the worker pushes the checkpoints to --out-repo itself
# what stops a forgotten VM (on-demand, ~$257/day), outermost last:
#   1. try/finally here, with SIGINT/SIGTERM/SIGHUP turned into exceptions so ^C and a closed terminal still tear down; ^C is ignored while tearing down
#   2. a detached watchdog process (own session) that tears the run down if this process dies without cleaning up (kill -9) or --max-hours (+ grace) passes. it does not survive the laptop being off
#   3. `uv run train-hot --reap` lists / deletes leftovers by name; every run also warns at start if there are any
#   no Azure-side backstop exists: Microsoft.DevTestLab isn't registered, so `az vm auto-shutdown` fails, and a guest-OS shutdown wouldn't stop billing (stopped != deallocated)
# every resource of a run is named <run>* (run = trn-YYYYmmdd-HHMMSS-xxx) so teardown / reaping is a prefix match inside the shared resource group, and nothing else there is touched
import argparse
import atexit
import getpass
import io
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"  # gitignored; a run lands in outputs/<azure|runpod|local>/<run>
SUB, TENANT, RG = "<azure-subscription-id>", "<tenant>.onmicrosoft.com", "hot-fellowship"
PREFIX, USER = "trn-", "azureuser"
VIT_REPO = "facebook/dinov3-vits16-pretrain-lvd1689m"  # gated: the token's account must have accepted the licence

ap = argparse.ArgumentParser(description="train the asymmetric segmenter on an HF dataset on an Azure H100; flags it doesn't know are passed to train_worker.py (--epochs, --batch-size, --lr, --img-size, ...)")
ap.add_argument("dataset", nargs="?", help="HF dataset link or id in the pipeline.layout format (project_id, tile_x, tile_y, image, labels)")
ap.add_argument("--out-repo", default=os.environ.get("OUT_REPO"), help="HF repo for the results (created private); results land in runs/<run>/. env OUT_REPO")
ap.add_argument("--revision", help="dataset tag / commit to train on, e.g. v1 (default: the main branch)")
ap.add_argument("--train-split", default="train"); ap.add_argument("--val-split", default="validation")
ap.add_argument("--max-hours", type=float, default=8, help="hard limit on VM lifetime: the worker stops itself ~25 min before, the watchdog deletes the VM at it (+30 min grace)")
ap.add_argument("--price", type=float, default=10.7, help="$/h used for the cost estimate (NCC40ads H100 v5 on-demand)")
ap.add_argument("--location", default="westeurope"); ap.add_argument("--size", default="Standard_NCC40ads_H100_v5")
ap.add_argument("--image", default="Canonical:0001-com-ubuntu-confidential-vm-jammy:22_04-lts-cvm:latest"); ap.add_argument("--disk-gb", type=int, default=512, help="OS disk; holds the dataset, the uint8 caches")
ap.add_argument("--ssh-source", help="CIDR allowed to reach port 22; default: this machine's public IP (looked up via api.ipify.org)")
ap.add_argument("--local", action="store_true", help="run the worker on this machine instead of an Azure VM: same job directory, arguments and log, nothing billed; the device defaults to mps on a Mac. --out-repo is optional then (results stay in outputs/local/<run>/job/out)")
ap.add_argument("--runpod", action="store_true", help="run on a RunPod GPU pod instead of an Azure VM: the pod is created over the REST API (key in $RUNPOD_API_KEY or ~/.config/runpod/api_key), the job runs over ssh and the pod is always deleted")
ap.add_argument("--gpu", default="NVIDIA GeForce RTX 4090,NVIDIA GeForce RTX 3090,NVIDIA RTX A5000,NVIDIA RTX A6000,NVIDIA A40,NVIDIA L40S", help="RunPod GPU type ids, comma separated, tried in this order"); ap.add_argument("--cloud", default="COMMUNITY", choices=["SECURE", "COMMUNITY"], help="RunPod cloud; community is about 2.5x cheaper, secure steadier. a pod that is slow or disappears is replaced and the job resumes from its last finished epoch")
ap.add_argument("--fallback-secure", action=argparse.BooleanOptionalAction, default=True, help="RunPod: when the community cloud has none of the GPUs, take them on the secure cloud (about 2.5x the price)")
ap.add_argument("--min-vcpu", type=int, default=16, help="RunPod: vCPUs per GPU wanted; the targets are computed on the CPU in the loader workers. 12 and 8 are tried when nothing has that many"); ap.add_argument("--budget", type=float, default=10, help="RunPod: dollars the pod may cost; the job is stopped before that (pod price x time, setup included)")
ap.add_argument("--ssh", metavar="HOST:PORT", help="run on a machine that already exists, e.g. a RunPod pod you deployed in the console (Connect -> SSH over exposed TCP); the pod deletes itself at the end if runpodctl and RUNPOD_POD_ID are there")
ap.add_argument("--ssh-key", default="~/.ssh/id_ed25519", help="private key for --ssh (the public half is what the pod was given); the ssh agent is not forwarded")
ap.add_argument("--runpod-image", default="runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"); ap.add_argument("--pod-disk-gb", type=int, default=60)
ap.add_argument("--dry-run", action="store_true", help="print the plan and the az commands, run nothing")
ap.add_argument("--validate-only", action="store_true", help="preflight + `az vm create --validate` (creates nothing, bills nothing), then exit")
ap.add_argument("--reap", action="store_true", help="list leftover runs of yours in the resource group and delete them; --reap-all includes other owners'")
ap.add_argument("--reap-all", action="store_true")
ap.add_argument("--watchdog", help=argparse.SUPPRESS); ap.add_argument("--parent", type=int, help=argparse.SUPPRESS); ap.add_argument("--deadline", type=float, help=argparse.SUPPRESS)

def log(*a): print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)
def die(msg) -> NoReturn: sys.exit(f"error: {msg}")

# ---- az ----
AZ: list[str] | None = [p] if (p := shutil.which("az")) else None
def az_cmd() -> list[str]:
    global AZ
    if AZ is None:  # resolve nix's az to its store path once, instead of paying `nix shell` startup on every call
        p = subprocess.run(["nix", "shell", "nixpkgs#azure-cli", "-c", "sh", "-c", "command -v az"], capture_output=True, text=True)
        if p.returncode or not p.stdout.strip(): die("no `az` on PATH and `nix shell nixpkgs#azure-cli` failed: " + p.stderr[-300:])
        AZ = [p.stdout.strip()]
    assert AZ is not None
    return AZ

az_rc = 0  # return code of the last az call, for callers that pass check=False
def az(*args, check=True, timeout=900, quiet=False):
    global az_rc
    cmd = [*az_cmd(), *args, "--only-show-errors"]
    if A.dry_run and any(a in ("create", "delete") for a in args[:4]):
        print("  DRY: az", shlex.join(args)); return ""
    try: p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: p = subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout}s")
    if p.returncode and check: raise RuntimeError(f"az {' '.join(args[:3])} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-600:]}")
    if p.returncode and not quiet: log(f"  (az {' '.join(args[:3])} failed: {(p.stderr or p.stdout).strip()[-200:]})")
    az_rc = p.returncode
    return p.stdout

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

def preflight_hf(ds, token):
    try: _, b = hf_get("https://huggingface.co/api/whoami-v2", token); who = json.loads(b)
    except urllib.error.HTTPError as e: die(f"HF token rejected ({e.code})")
    log(f"HF: token of {who.get('name')} ({who.get('auth', {}).get('accessToken', {}).get('displayName', 'unnamed token')})")
    for what, url in (("dataset " + ds, f"https://huggingface.co/api/datasets/{ds}" + (f"/revision/{A.revision}" if A.revision else "")), ("DINOv3 licence", f"https://huggingface.co/{VIT_REPO}/resolve/main/config.json")):
        try: hf_get(url, token, "HEAD" if "resolve" in url else "GET")
        except urllib.error.HTTPError as e: die(f"no access to {what} ({e.code}): " + ("accept the licence at https://huggingface.co/" + VIT_REPO if "licence" in what else "check the link / token"))
    ns = (A.out_repo or "/").split("/")[0]
    if A.out_repo and ns != who.get("name") and ns not in [o.get("name") for o in who.get("orgs", [])]: log(f"WARNING: {ns} isn't {who.get('name')} or one of its orgs as far as this token shows; the final push may fail (fine-grained tokens often hide orgs)")
    try:  # best effort: catch wrong column names before paying for a GPU
        _, b = hf_get(f"https://datasets-server.huggingface.co/splits?dataset={ds}", token); sp = json.loads(b)["splits"]
        cfg = sp[0]["config"]; have = {s["split"] for s in sp if s["config"] == cfg}
        _, b = hf_get(f"https://datasets-server.huggingface.co/info?dataset={ds}&config={cfg}", token); cols = set(json.loads(b)["dataset_info"]["features"])
        want = ["project_id", "tile_x", "tile_y", "image", "labels"]  # pipeline.layout.SCHEMA
        if [c for c in want if c not in cols]: die(f"dataset columns {sorted(cols)} lack {[c for c in want if c not in cols]}: not the pipeline.layout format")
        if A.train_split not in have: die(f"no '{A.train_split}' split (has {sorted(have)}); set --train-split")
        log(f"HF: columns ok, splits {sorted(have)}" + ("" if A.val_split in have else f"  (no '{A.val_split}': 2% of train will be held out)"))
    except SystemExit: raise
    except Exception as e: log(f"HF: couldn't pre-check columns/splits ({type(e).__name__}); the worker will check after the download")

def validate_deployment(create):
    """ARM-validate the VM create (creates and bills nothing). az 2.89 on python 3.14 crashes while printing validation errors, so run with --debug and dig the ARM errors out of the log"""
    p = subprocess.run([*az_cmd(), *create, "--validate", "--debug"], capture_output=True, text=True, timeout=300)
    if p.returncode == 0: return
    errs = list(dict.fromkeys(f"{c}: {m.strip()}" for c, m in re.findall(r"(?:^|\t)\((\w+)\) ([^\n]{0,300})", p.stderr, re.M) if c not in ("InvalidTemplateDeployment", "DeploymentFailed")))
    hint = "\n  -> the subscription can't deploy to this region at all (every resource is refused). Ask the admin to open an Azure support request: Service and subscription limits -> Region access -> " + A.location if any("locationineligible" in e for e in errs) else ""
    raise RuntimeError("Azure refuses this deployment, nothing was created:\n  " + ("\n  ".join(errs[:6]) or p.stderr.strip()[-400:]) + hint)

# ---- teardown ----
def run_resources(run):
    out = az("resource", "list", "-g", RG, "--query", f"[?starts_with(name,'{run}')].id", "-o", "tsv", check=False, quiet=True)
    return None if az_rc else out.split()

def teardown(run):
    """delete every resource named <run>*; True only if a successful listing came back empty"""
    if A.runpod: return rp_teardown(run)
    for attempt in range(8):
        ids = run_resources(run)
        if ids == []: return True
        if ids is None: log("  teardown: listing failed (login expired?), retrying"); time.sleep(15); continue
        ids.sort(key=lambda i: 0 if "/virtualMachines/" in i else 1 if "/networkInterfaces/" in i else 2)  # VM, then NIC, then what they held; leftovers retry next pass
        for i in ids:
            log(f"  deleting {i.rsplit('/', 3)[-3]}/{i.rsplit('/', 1)[-1]}")
            az("vm", "delete", "--ids", i, "--yes", check=False, timeout=900) if "/virtualMachines/" in i else az("resource", "delete", "--ids", i, check=False, timeout=600)
        time.sleep(5)
    return False

def out_root(): return OUTPUTS / ("runpod" if A.runpod or A.ssh else "azure")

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
            ok = teardown(run); state.write_text("clean" if ok else "FAILED"); log("watchdog: " + ("done" if ok else f"COULD NOT DELETE {run}, run: uv run train-hot --reap")); return
        time.sleep(30)

# ---- reaping ----
def reap():
    if A.runpod:
        pods = [p for p in rp_pods() if p["name"].startswith(PREFIX)]
        if not pods: print("nothing to reap"); return
        for p in pods: print(f"  {p['name']}  {p.get('costPerHr')}$/h  {p.get('desiredStatus')}", "  ->", "deleted" if rp_teardown(p["name"]) else "STILL THERE")
        return
    vms = json.loads(az("vm", "list", "-g", RG, "--query", f"[?starts_with(name,'{PREFIX}')].{{name:name,tags:tags,state:provisioningState}}", "-o", "json") or "[]")
    names = {m.group(0) for r in json.loads(az("resource", "list", "-g", RG, "--query", f"[?starts_with(name,'{PREFIX}')].name", "-o", "json") or "[]") if (m := re.match(rf"^{PREFIX}\d{{8}}-\d{{6}}-\w{{3}}", r))}
    me, owners = getpass.getuser(), {v["name"]: (v.get("tags") or {}).get("owner") for v in vms}
    if not names: print("nothing to reap"); return
    for r in sorted(names):
        o = owners.get(r); mine = o == me; print(f"  {r}  owner={o or '?'}{'  (yours)' if mine else ''}")
        if mine or A.reap_all: print("    ->", "deleted" if teardown(r) else "STILL THERE")
        else: print("    -> skipped (not yours; --reap-all to include)")

# ---- runpod (REST API, stdlib http) ----
RP = "https://rest.runpod.io/v1"
def rp_key():
    if os.environ.get("RUNPOD_API_KEY"): return os.environ["RUNPOD_API_KEY"].strip()
    f = Path("~/.config/runpod/api_key").expanduser()
    if f.exists(): return f.read_text().strip()
    die("no RunPod key: set RUNPOD_API_KEY or put it in ~/.config/runpod/api_key (chmod 600)")

def rp(method, path, body=None, timeout=60):
    """(status, parsed json or text); an HTTP error is returned, not raised"""
    r = urllib.request.Request(RP + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Authorization": f"Bearer {rp_key()}", "Content-Type": "application/json", "User-Agent": "train-hot"})  # cloudflare in front of the API refuses the default python agent
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: raw, code = f.read(), f.status
    except urllib.error.HTTPError as e: raw, code = e.read(), e.code
    try: return code, json.loads(raw) if raw else None
    except ValueError: return code, raw.decode(errors="replace")[:300]

def rp_pods():
    code, pods = rp("GET", "/pods")
    if code != 200 or not isinstance(pods, list): raise RuntimeError(f"RunPod: listing pods failed ({code}): {pods}")
    return pods

def rp_teardown(run):
    """terminate every pod named <run>; True only if a successful listing came back without it"""
    for attempt in range(8):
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
    def __init__(self, host, keydir, user=USER, port=22, home=f"/home/{USER}", key=None):
        self.host, self.user, self.port, self.home = host, user, port, home
        # IdentitiesOnly: the agent's other keys would use up the server's authentication attempts; key + known_hosts are per run
        self.o = ["-i", key or f"{keydir}/key", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no", "-o", f"UserKnownHostsFile={keydir}/known", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                  "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR"]
    def ssh(self, cmd, input=None, timeout=90, text=True) -> subprocess.CompletedProcess[Any]:
        try: return subprocess.run(["ssh", "-p", str(self.port), *self.o, f"{self.user}@{self.host}", cmd], input=input, capture_output=True, text=text, timeout=timeout)
        except subprocess.TimeoutExpired: return subprocess.CompletedProcess(cmd, 124, "" if text else b"", "timeout")
    def put(self, src, dst): return subprocess.run(["scp", "-P", str(self.port), *self.o, str(src), f"{self.user}@{self.host}:{dst}"], capture_output=True, text=True, timeout=300)
    def fetch(self, dst):  # results as a tar stream (no scp path quirks); only plain files with safe names are written
        r = self.ssh(f"cd {self.home} && tar cf - job/out job/run.log -C /var/log setup.log 2>/dev/null", text=False, timeout=300)
        try:
            with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
                for m in t:
                    if m.isfile() and not m.name.startswith("/") and ".." not in Path(m.name).parts:
                        out = Path(dst) / m.name.removeprefix("job/"); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(t.extractfile(m).read())  # pyright: ignore[reportOptionalMemberAccess]
        except tarfile.TarError as e: log(f"  couldn't read results from the VM: {e}")

SETUP = r"""#!/bin/bash
# cloud-init user-data; marker files tell train.py how it went. the NCC H100 is a CVM: it needs the OPEN kernel modules, so the driver comes from the -open server branch
exec > >(tee -a /var/log/setup.log) 2>&1
set -euxo pipefail
trap 'touch /var/lib/setup-failed' ERR
export DEBIAN_FRONTEND=noninteractive
APT="apt-get -y -o DPkg::Lock::Timeout=900"   # first boot races unattended-upgrades for the dpkg lock
$APT update
$APT install build-essential git curl python3-pip
$APT install linux-modules-nvidia-570-server-open-$(uname -r) nvidia-driver-570-server-open || $APT install linux-headers-$(uname -r) nvidia-driver-570-server-open
modprobe nvidia
nvidia-smi conf-compute -srs 1 || true   # GPU ready state in confidential-computing mode
nvidia-smi
pip3 install uv
touch /var/lib/setup-ok
"""

def my_ip():
    with urllib.request.urlopen("https://api.ipify.org", timeout=15) as f: return f.read().decode().strip() + "/32"

def fmt_cost(t0): return f"${(time.time() - t0) / 3600 * A.price:.2f} ({(time.time() - t0) / 60:.0f} min)"

def run_local(run, wargs, tok):
    """the same job as on the VM (a job/ directory with the worker and postprocess.py, the arguments, run.log, out/), run here with uv instead of over ssh"""
    job = OUTPUTS / "local" / run / "job"; job.mkdir(parents=True)
    for f in (HERE / "train_worker.py", HERE.parent / "inference" / "postprocess.py"): shutil.copy(f, job)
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
    r = box.ssh("mkdir -p ~/job"); assert r.returncode == 0, f"mkdir on the machine failed: {r.stderr[-200:]}"
    for f in (HERE / "train_worker.py", HERE.parent / "inference" / "postprocess.py", Path(keydir) / "run.sh"): assert box.put(f, "job/").returncode == 0, "scp failed"  # postprocess.py is the watershed behind the panoptic quality
    # the token goes over ssh into a 0600 file, not into custom-data (that is readable from the instance metadata service and stored in the VM's ARM model)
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
        elif time.time() - last_ok > 1800: raise RuntimeError("lost ssh to the VM for 30 min")
        if time.time() - last_cost > 300: log(f"--- running {fmt_cost(t0)} ---"); last_cost = time.time()
        if time.time() - t0 > hours * 3600: raise RuntimeError(f"the {hours:.1f} h limit reached")
        time.sleep(20)
    raise RuntimeError('unreachable')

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
HEALTHY_SPS = {"NVIDIA GeForce RTX 3090": 149, "NVIDIA GeForce RTX 4090": 229, "NVIDIA GeForce RTX 5090": 300}  # training samples/s of healthy pods (batch 32, 512 px, 2026-10-12)
SLOW_FRAC = .6  # a pod below this part of that is replaced: a bad host once trained at 0.3x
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
            st, pod = rp("GET", f"/pods/{pid}")
            if isinstance(pod, dict) and pod.get("publicIp") and (pod.get("portMappings") or {}).get("22"): return pod
            time.sleep(10)
        log(f"  pod {pid} got no ssh port in 6 min, replacing it"); mark("pod_replaced", pod=pid); rp("DELETE", f"/pods/{pid}")
    raise RuntimeError("no pod with an ssh port could be started")

def connect(pod, keydir, hours):
    """ssh into the pod, set its self-delete timer, make sure uv is there; (box, gpu name)"""
    ip, port = pod["publicIp"], int(pod["portMappings"]["22"]); log(f"pod up at {ip}:{port} after {fmt_cost(T_RUN)}"); mark("pod_ready")
    box = Box(ip, keydir, user="root", port=port, home="/root")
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
    files = [f for f in (outdir / "out" / n for n in RESUME_FILES) if f.exists()]
    if not any(f.name == "resume.pt" for f in files): return False
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for f in files: t.add(f, arcname=f.name)
    r = box.ssh("mkdir -p ~/job/out && tar xf - -C ~/job/out", input=buf.getvalue(), text=False, timeout=300)
    if r.returncode: raise RuntimeError("copying the resume files to the pod failed")
    log("continuing from the last finished epoch of the earlier pod"); return True

def run_runpod(run, wargs_for, tok, outdir):
    """the same job on a RunPod pod: created over the REST API with a per-run ssh key, always deleted at the end (try/finally, the watchdog, or --runpod --reap). a pod that trains too slowly or disappears is replaced and the job resumes"""
    price = None; A.price = 0  # until the pod reports its own price (the Azure default would be wrong here)
    try:
        gt = rp_gql('query { gpuTypes(input: {id: "%s"}) { memoryInGb lowestPrice(input: {gpuCount: 1, secureCloud: %s}) { uninterruptablePrice stockStatus } } }' % (A.gpu.split(",")[0], str(A.cloud == "SECURE").lower()))["gpuTypes"]
        lp = (gt[0].get("lowestPrice") or {}) if gt else {}; price = lp.get("uninterruptablePrice"); log(f"RunPod: {A.gpu.split(',')[0]}, {A.cloud.lower()} cloud, from ${price}/h, stock {lp.get('stockStatus')}")
    except Exception as e: log(f"RunPod: couldn't look up the price ({type(e).__name__})")
    if not A.dry_run:
        old = [p["name"] for p in rp_pods() if p["name"].startswith(PREFIX)]
        if old: log(f"WARNING: pods already running: {old}  (billing! `uv run train-hot --runpod --reap` deletes them)")
    hours = hours_for(price)
    log(f"run {run}: pod {A.gpu} x1 (>= {A.min_vcpu} vCPU if available), limit {hours:.1f} h = at most ~${hours * (price or 0):.0f} of the ${A.budget:.0f} budget")
    log(f"worker: train_worker.py {shlex.join(wargs_for(hours))}")
    outdir.mkdir(parents=True, exist_ok=True)
    keydir = tempfile.mkdtemp(prefix="trn-key-"); atexit.register(shutil.rmtree, keydir, True)
    t0, code, box, wd = None, 1, None, None
    def on_signal(n, _): raise SystemExit(128 + n)
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, on_signal)
    try:
        if not A.dry_run:
            wd = subprocess.Popen([sys.executable, __file__, "--runpod", "--watchdog", run, "--parent", str(os.getpid()), "--deadline", str(time.time() + hours * 3600 + 1800)],
                                  start_new_session=True, stdin=subprocess.DEVNULL, stdout=open(outdir / "watchdog.log", "w"), stderr=subprocess.STDOUT)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{keydir}/key", "-C", run], check=True)
        body = {"name": run, "imageName": A.runpod_image, "computeType": "GPU", "cloudType": A.cloud, "gpuTypeIds": A.gpu.split(","), "gpuTypePriority": "custom", "gpuCount": 1, "containerDiskInGb": A.pod_disk_gb, "volumeInGb": 0,
                "minVCPUPerGPU": A.min_vcpu, "minRAMPerGPU": 16, "ports": ["22/tcp"], "supportPublicIp": True, "allowedCudaVersions": ["12.8", "12.9", "13.0"], "env": {"PUBLIC_KEY": (Path(keydir) / "key.pub").read_text().strip()}}
        if A.dry_run: log("dry run: POST /pods " + json.dumps({**body, "env": {"PUBLIC_KEY": "<per-run key>"}})); code = 0; return
        t0 = time.time(); log("creating the pod (billing starts when it runs)"); mark("create_pod")
        for _ in range(MAX_PODS):
            pod = start_pod(body); hours = hours_for(A.price)
            box, gpu = connect(pod, keydir, hours); mark("setup_done")
            extra = [*(["--resume"] if restore(box, outdir) else []), *(["--min-sps", str(round(SLOW_FRAC * HEALTHY_SPS[gpu]))] if gpu in HEALTHY_SPS and "--min-sps" not in EXTRA else [])]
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
        if box is not None: log("collecting results"); box.fetch(outdir)
        if not A.dry_run:
            log("tearing down"); ok = rp_teardown(run); mark("torn_down", ok=ok)
            (outdir / "timeline.json").write_text(json.dumps({"run": run, "gpu_requested": A.gpu, "cloud": A.cloud, "price_per_hr": A.price, "events": EVENTS}, indent=1))
            (outdir / "state").write_text("clean" if ok else "FAILED")
            if not ok: log(f"!!! COULD NOT CONFIRM DELETION of {run}. Billing continues until it is gone. Run: uv run train-hot --runpod --reap  (or open the RunPod console) !!!"); code = code or 2
            else: log(f"pod {run} deleted")
        if t0: log(f"estimated cost {fmt_cost(t0)}  (${A.price}/h; actual billing may differ)")
        log(f"outputs: {outdir}")
    sys.exit(code)


def run_existing(run, wargs_for, tok, outdir):
    """the same job on a machine that already exists (a pod deployed by hand); nothing here can create or bill, but the pod is removed from the inside at the end and by a timer"""
    host, _, port = A.ssh.rpartition(":")
    if not host or not port.isdigit(): die("--ssh wants HOST:PORT")
    hours = A.max_hours; A.price = 0
    outdir.mkdir(parents=True, exist_ok=True); keydir = tempfile.mkdtemp(prefix="trn-key-"); atexit.register(shutil.rmtree, keydir, True)
    log(f"run {run}: existing machine {host}:{port}, limit {hours:.1f} h"); log(f"worker: train_worker.py {shlex.join(wargs_for(hours))}")
    if A.dry_run: return 0
    t0, code, box = time.time(), 1, None
    def on_signal(n, _): raise SystemExit(128 + n)
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, on_signal)
    can_remove = False
    try:
        box = Box(host, keydir, user="root", port=int(port), home="/root", key=str(Path(A.ssh_key).expanduser()))
        for _ in range(30):
            if box.ssh("true", timeout=30).returncode == 0: break
            time.sleep(10)
        else: raise RuntimeError("ssh never came up")
        log("GPU: " + box.ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").stdout.strip())
        can_remove = box.ssh(POD_ENV + 'command -v runpodctl >/dev/null && test -n "$RUNPOD_POD_ID" -a -n "$RUNPOD_API_KEY"').returncode == 0
        if can_remove:  # a timer on the pod itself, for the case that this process dies
            box.ssh(POD_ENV + f'setsid nohup bash -c "sleep {int(hours * 3600 + 1800)}; runpodctl remove pod $RUNPOD_POD_ID" > /dev/null 2>&1 < /dev/null &')
            log(f"the pod removes itself in {hours + .5:.1f} h at the latest, and when the job ends")
        else: log("WARNING: no runpodctl / RUNPOD_POD_ID on this machine: it is NOT removed automatically, stop it yourself in the console when this ends")
        r = box.ssh("command -v uv >/dev/null || pip install -q uv 2>&1 | tail -2; uv --version", timeout=300)
        if r.returncode: raise RuntimeError("couldn't install uv: " + (r.stdout + r.stderr)[-300:])
        code = run_job(box, keydir, [*wargs_for(hours), *device_args(), *procs_args(box)], tok, t0, hours, outdir)
    except BaseException as e:
        log(f"FAILED: {type(e).__name__}: {e}"); code = code if code not in (0, None) else 1
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(s, signal.SIG_IGN)
        if box is not None:
            log("collecting results"); box.fetch(outdir)
            if can_remove: log("removing the pod"); box.ssh(POD_ENV + "runpodctl remove pod $RUNPOD_POD_ID", timeout=60)
        log(f"ran {(time.time() - t0) / 60:.0f} min; outputs: {outdir}")
    sys.exit(code)

def main():
    global A, EXTRA
    A, EXTRA = ap.parse_known_args()
    if A.watchdog: return watchdog(A.watchdog, A.parent, A.deadline)
    if A.reap or A.reap_all: return reap()
    if not A.dataset: ap.error("dataset is required")
    if not A.out_repo and not A.local and not A.runpod and not A.ssh: die("--out-repo (or env OUT_REPO) is required: that's where the checkpoints go")
    ds = dataset_id(A.dataset)
    run = f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    outdir = out_root() / run
    tok = "<token>" if A.dry_run else hf_token(); me = getpass.getuser()
    # worker arguments: what we know + whatever the user passed that we don't parse (epochs, lr, ...)
    def wargs_for(hours): return [ds, "--work", "work", "--out", "out", "--run-id", run, *(["--out-repo", A.out_repo] if A.out_repo else []), "--train-split", A.train_split, "--val-split", A.val_split, "--max-minutes", str(int(hours * 60 - 25)), *(["--revision", A.revision] if A.revision else []), *EXTRA]
    wargs = wargs_for(A.max_hours)
    if sum([A.runpod, A.local, bool(A.ssh)]) > 1: ap.error("--runpod, --local and --ssh are exclusive")
    if A.ssh:
        if not A.dry_run: preflight_hf(ds, tok)
        return run_existing(run, wargs_for, tok, outdir)
    if A.runpod:
        if not A.dry_run: preflight_hf(ds, tok)
        return run_runpod(run, wargs_for, tok, outdir)
    if A.local:
        if not A.dry_run: preflight_hf(ds, tok)
        return run_local(run, wargs, tok)
    if not A.dry_run:
        acct = json.loads(az("account", "show", "-o", "json", check=False) or "{}")
        if acct.get("id") != SUB: die(f"az isn't logged in to the sponsorship subscription (got {acct.get('id')}). run: az login --tenant {TENANT}")
        az("account", "get-access-token", "--query", "expiresOn", "-o", "tsv"); log(f"az: {acct['user']['name']} @ {acct['name']}")
        preflight_hf(ds, tok)
        old = json.loads(az("vm", "list", "-g", RG, "--query", f"[?starts_with(name,'{PREFIX}')].name", "-o", "json") or "[]")
        if old: log(f"WARNING: runs already in {RG}: {old}  (billing! `uv run train-hot --reap` deletes yours; the quota is 2 machines)")
        use = json.loads(az("vm", "list-usage", "-l", A.location, "--query", "[?contains(name.value,'NCCads')]|[0]", "-o", "json") or "null")
        if use and int(use["limit"]) - int(use["currentValue"]) < 40: die(f"no GPU quota left in {A.location} ({use['currentValue']}/{use['limit']} vCPUs in use): another run or a leftover VM holds it")
    log(f"run {run}: {ds} -> {A.out_repo}/runs/{run}  {A.size} in {A.location}, limit {A.max_hours}h = at most ~${A.max_hours * A.price:.0f}")
    log(f"worker: train_worker.py {shlex.join(wargs)}")
    if A.dry_run: log("dry run: the az commands below are what would execute")

    outdir.mkdir(parents=True, exist_ok=True)
    keydir = tempfile.mkdtemp(prefix="trn-key-"); atexit.register(shutil.rmtree, keydir, True)
    t0, code, box, wd = None, 1, None, None
    def on_signal(n, _): raise SystemExit(128 + n)  # so `finally` (the teardown) runs for kill / closed terminal; SIGINT already raises KeyboardInterrupt
    for s in (signal.SIGTERM, signal.SIGHUP): signal.signal(s, on_signal)
    try:
        if not A.dry_run:  # the watchdog starts before anything exists, so even a crash mid-create is covered
            wd = subprocess.Popen([sys.executable, __file__, *(["--runpod"] if A.runpod else []), "--watchdog", run, "--parent", str(os.getpid()), "--deadline", str(time.time() + A.max_hours * 3600 + 1800)],
                                  start_new_session=True, stdin=subprocess.DEVNULL, stdout=open(outdir / "watchdog.log", "w"), stderr=subprocess.STDOUT)
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", f"{keydir}/key", "-C", run], check=True)
        try: src = A.ssh_source or ("<your-ip>/32" if A.dry_run else my_ip())
        except OSError as e: raise RuntimeError(f"couldn't look up this machine's public IP ({e}); pass --ssh-source CIDR")
        log(f"ssh allowed from {src}")
        (Path(keydir) / "setup.sh").write_text(SETUP)
        tags = ["purpose=dinov3-train", f"run={run}", f"owner={me}", f"created={datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}"]
        create = ["vm", "create", "-g", RG, "-n", run, "-l", A.location, "--size", A.size, "--image", A.image,
                  "--security-type", "ConfidentialVM", "--os-disk-security-encryption-type", "VMGuestStateOnly", "--enable-secure-boot", "true", "--enable-vtpm", "true",
                  "--admin-username", USER, "--authentication-type", "ssh", "--ssh-key-values", f"{keydir}/key.pub",
                  "--os-disk-size-gb", str(A.disk_gb), "--os-disk-name", f"{run}-osdisk", "--storage-sku", "Premium_LRS", "--os-disk-delete-option", "Delete", "--nic-delete-option", "Delete",
                  "--public-ip-address", f"{run}-ip", "--public-ip-sku", "Standard", "--vnet-name", f"{run}-vnet", "--subnet", "default", "--nsg", f"{run}-nsg", "--nsg-rule", "NONE",
                  "--custom-data", f"{keydir}/setup.sh", "--tags", *tags, "-o", "json"]
        if not A.dry_run: validate_deployment(create)
        if A.validate_only: log("validate: ok, Azure accepts this deployment (nothing was created)"); code = 0; return
        # SSH only from one address, on a NSG of this run
        az("network", "nsg", "create", "-g", RG, "-n", f"{run}-nsg", "-l", A.location, "--tags", *tags, "-o", "none")
        az("network", "nsg", "rule", "create", "-g", RG, "--nsg-name", f"{run}-nsg", "-n", "ssh", "--priority", "100", "--access", "Allow", "--direction", "Inbound", "--protocol", "Tcp",
           "--destination-port-ranges", "22", "--source-address-prefixes", src, "-o", "none")
        t0 = time.time(); log("creating VM (billing starts now)")
        vm = json.loads(az(*create, timeout=1500) or "{}"); ip = vm.get("publicIpAddress", "DRY-RUN-IP")
        if A.dry_run: log("dry run: stopping before ssh / training"); code = 0; return
        log(f"VM up at {ip} after {fmt_cost(t0)}"); box = Box(ip, keydir)
        for _ in range(60):
            if box.ssh("true", timeout=30).returncode == 0: break
            time.sleep(10)
        else: raise RuntimeError("ssh never came up")
        log("waiting for cloud-init (NVIDIA driver, uv)")
        for _ in range(180):  # up to 30 min
            r = box.ssh("test -f /var/lib/setup-failed && echo FAILED; test -f /var/lib/setup-ok && echo OK; true").stdout
            if "FAILED" in r: raise RuntimeError("setup failed on the VM:\n" + box.ssh("tail -40 /var/log/setup.log").stdout)
            if "OK" in r: break
            time.sleep(10)
        else: raise RuntimeError("setup timed out:\n" + box.ssh("tail -20 /var/log/setup.log").stdout)
        log("GPU: " + box.ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").stdout.strip())
        code = run_job(box, keydir, wargs, tok, t0, A.max_hours)
    except BaseException as e:
        log(f"FAILED: {type(e).__name__}: {e}"); code = code if code not in (0, None) else 1
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP): signal.signal(s, signal.SIG_IGN)  # nothing interrupts the cleanup
        if box is not None:  # results first (small), while the VM still exists
            log("collecting results"); box.fetch(outdir)
        if not A.dry_run:
            log("tearing down"); ok = teardown(run)
            (outdir / "state").write_text("clean" if ok else "FAILED")
            if not ok: log(f"!!! COULD NOT CONFIRM DELETION of {run}. Billing continues until it is gone. Run: az login --tenant {TENANT}; uv run train-hot --reap  (or az resource list -g {RG}) !!!"); code = code or 2
            else: log(f"all resources of {run} deleted")
        if t0: log(f"estimated cost {fmt_cost(t0)}  (on-demand ${A.price}/h; actual billing may differ)")
        log(f"outputs: {outdir}" + (f"   hub: https://huggingface.co/{A.out_repo}/tree/main/runs/{run}" if code == 0 and not A.validate_only and not A.dry_run else ""))
    sys.exit(code)

if __name__ == "__main__":
    main()
