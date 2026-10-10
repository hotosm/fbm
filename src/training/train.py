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
OUTPUTS = HERE.parents[1] / "outputs" / "azure"  # <repo>/outputs, which is gitignored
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

def pid_alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False

def watchdog(run, parent, deadline):
    state = OUTPUTS / run / "state"
    while True:
        if state.exists() and state.read_text().strip() == "clean": return
        why = "parent died without cleaning up" if not pid_alive(parent) else "deadline passed" if time.time() > deadline else None
        if why:
            log(f"watchdog: {why}, tearing down {run}")
            ok = teardown(run); state.write_text("clean" if ok else "FAILED"); log("watchdog: " + ("done" if ok else f"COULD NOT DELETE {run}, run: uv run train-hot --reap")); return
        time.sleep(30)

# ---- reaping ----
def reap():
    vms = json.loads(az("vm", "list", "-g", RG, "--query", f"[?starts_with(name,'{PREFIX}')].{{name:name,tags:tags,state:provisioningState}}", "-o", "json") or "[]")
    names = {m.group(0) for r in json.loads(az("resource", "list", "-g", RG, "--query", f"[?starts_with(name,'{PREFIX}')].name", "-o", "json") or "[]") if (m := re.match(rf"^{PREFIX}\d{{8}}-\d{{6}}-\w{{3}}", r))}
    me, owners = getpass.getuser(), {v["name"]: (v.get("tags") or {}).get("owner") for v in vms}
    if not names: print("nothing to reap"); return
    for r in sorted(names):
        o = owners.get(r); mine = o == me; print(f"  {r}  owner={o or '?'}{'  (yours)' if mine else ''}")
        if mine or A.reap_all: print("    ->", "deleted" if teardown(r) else "STILL THERE")
        else: print("    -> skipped (not yours; --reap-all to include)")

# ---- ssh ----
class Box:
    def __init__(self, host, keydir):
        self.host, self.o = host, ["-i", f"{keydir}/key", "-o", f"UserKnownHostsFile={keydir}/known", "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes",
                             "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR"]  # key + known_hosts are per run
    def ssh(self, cmd, input=None, timeout=90, text=True) -> subprocess.CompletedProcess[Any]:
        try: return subprocess.run(["ssh", *self.o, f"{USER}@{self.host}", cmd], input=input, capture_output=True, text=text, timeout=timeout)
        except subprocess.TimeoutExpired: return subprocess.CompletedProcess(cmd, 124, "" if text else b"", "timeout")
    def put(self, src, dst): return subprocess.run(["scp", *self.o, str(src), f"{USER}@{self.host}:{dst}"], capture_output=True, text=True, timeout=300)
    def fetch(self, dst):  # results as a tar stream (no scp path quirks); only plain files with safe names are written
        r = self.ssh(f"cd /home/{USER} && tar cf - job/out job/run.log -C /var/log setup.log 2>/dev/null", text=False, timeout=300)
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
    job = OUTPUTS.parent / "local" / run / "job"; job.mkdir(parents=True)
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

def main():
    global A, EXTRA
    A, EXTRA = ap.parse_known_args()
    if A.watchdog: return watchdog(A.watchdog, A.parent, A.deadline)
    if A.reap or A.reap_all: return reap()
    if not A.dataset: ap.error("dataset is required")
    if not A.out_repo and not A.local: die("--out-repo (or env OUT_REPO) is required: that's where the checkpoints go")
    ds = dataset_id(A.dataset)
    run = f"{PREFIX}{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)[:3]}"
    outdir = OUTPUTS / run
    tok = "<token>" if A.dry_run else hf_token(); me = getpass.getuser()
    # worker arguments: what we know + whatever the user passed that we don't parse (epochs, lr, ...)
    wargs = [ds, "--work", "work", "--out", "out", "--run-id", run, *(["--out-repo", A.out_repo] if A.out_repo else []), "--train-split", A.train_split, "--val-split", A.val_split, "--max-minutes", str(int(A.max_hours * 60 - 25)), *(["--revision", A.revision] if A.revision else []), *EXTRA]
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
            wd = subprocess.Popen([sys.executable, __file__, "--watchdog", run, "--parent", str(os.getpid()), "--deadline", str(time.time() + A.max_hours * 3600 + 1800)],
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
        run_sh = ("#!/bin/bash\ncd ~/job\nset -a; . ./.env; set +a\nexport UV_NO_PROGRESS=1\n"
                  f"uv run --python 3.12 train_worker.py {shlex.join(wargs)} > run.log 2>&1\necho $? > exit_code\n")
        (Path(keydir) / "run.sh").write_text(run_sh)
        assert box.ssh("mkdir -p ~/job").returncode == 0
        for f in (HERE / "train_worker.py", HERE.parent / "inference" / "postprocess.py", Path(keydir) / "run.sh"): assert box.put(f, "job/").returncode == 0, "scp failed"  # postprocess.py is the watershed behind the panoptic quality
        # the token goes over ssh into a 0600 file, not into custom-data (that is readable from the instance metadata service and stored in the VM's ARM model)
        assert box.ssh("umask 077; cat > ~/job/.env", input=f"HF_TOKEN={tok}\nHF_HUB_DISABLE_TELEMETRY=1\n").returncode == 0
        assert box.ssh("cd ~/job && setsid nohup bash run.sh > /dev/null 2>&1 < /dev/null &").returncode == 0
        log("training started; streaming log (cost is an estimate from the on-demand price)")
        off, last_ok, last_cost = 0, time.time(), 0
        while True:
            r = box.ssh(f"cd ~/job; tail -c +{off + 1} run.log 2>/dev/null | head -c 200000; echo; echo @@EXIT:$(cat exit_code 2>/dev/null)", timeout=60, text=False)
            if r.returncode == 0 and b"@@EXIT:" in r.stdout:
                last_ok = time.time(); body, _, ex = r.stdout.rpartition(b"@@EXIT:"); body = body[:-1]  # the lone newline of the `echo`
                off += len(body)
                if body.strip(): print(body.decode(errors="replace").rstrip("\n"), flush=True)
                if ex.strip():
                    code = int(ex.strip()); log(f"worker exited with {code}"); break
            elif time.time() - last_ok > 1800: raise RuntimeError("lost ssh to the VM for 30 min")
            if time.time() - last_cost > 300: log(f"--- running {fmt_cost(t0)} ---"); last_cost = time.time()
            if time.time() - t0 > A.max_hours * 3600: raise RuntimeError(f"--max-hours {A.max_hours} reached")
            time.sleep(20)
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
