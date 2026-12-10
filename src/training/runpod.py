"""RunPod: its REST API, the pods of a run, and ssh into a pod. Nothing here knows what runs on a pod or what the run is for.

A pod belongs to a run and is named after it (`trn-YYYYmmdd-HHMMSS-xxx`), so tearing a run down and reaping what is left over are name matches.
"""

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict, overload

from training.js import JSON, num, string

REST = "https://api.runpod.io/v2"
GONE = ("EXITED", "ERROR", "TERMINATED")  # the statuses of a pod that is no longer running or about to
PREFIX = "trn-"  # of the name of every pod a run rents
RETRIES = 8  # tries of a request when the connection fails: about 5 minutes
POD_ENV = (  # ssh sessions on a pod do not inherit the container's environment: this puts its pod id and API key back
    "eval \"$(tr '\\0' '\\n' </proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | sed \"s/^\\([^=]*\\)=\\(.*\\)$/export \\1='\\2'/\")\"; "
)

type Log = Callable[..., None]


def log(*parts: object) -> None:
    print(f"[{datetime.now():%H:%M:%S}]", *parts, flush=True)


class PodLost(Exception):
    """The pod of a run no longer exists."""


class Pod(TypedDict):
    """The fields of a RunPod pod that are read."""

    id: str
    name: str
    status: str | None  # PROVISIONING, STARTING, RUNNING, EXITED, ERROR or TERMINATED
    costPerHr: float | None
    vcpuCount: float | None
    memoryInGb: float | None
    publicIp: str  # of the direct ssh endpoint
    portMappings: dict[str, int]  # container port -> public port, of the direct ssh endpoint only


def pod_of(raw: JSON) -> Pod:
    """A pod from the API's answer. A missing id or name is an error: an empty one would make a teardown `DELETE /pods/`."""
    if not isinstance(raw, dict):
        raise TypeError(f"RunPod: a pod came back as {raw!r}")
    identity, name = raw.get("id"), raw.get("name")
    if not isinstance(identity, str) or not isinstance(name, str):
        raise TypeError(f"RunPod: a pod without a text id and name: {raw!r}")
    ssh, gpu = raw.get("ssh"), raw.get("gpu")
    direct = ssh.get("direct") if isinstance(ssh, dict) else None  # null until the pod has its `22/tcp` mapping
    host = string(direct.get("host")) if isinstance(direct, dict) else None
    port = direct.get("port") if isinstance(direct, dict) else None
    return {
        "id": identity,
        "name": name,
        "status": string(raw.get("status")),
        "costPerHr": num(raw.get("cost")),
        "vcpuCount": num(gpu.get("vcpuCount")) if isinstance(gpu, dict) else None,
        "memoryInGb": num(gpu.get("memory")) if isinstance(gpu, dict) else None,
        "publicIp": host or "",
        "portMappings": {"22": port} if host and isinstance(port, int) else {},
    }


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    file = Path("~/.config/runpod/api_key").expanduser()
    if file.exists():
        return file.read_text().strip()
    raise SystemExit("error: no RunPod key: set RUNPOD_API_KEY or put it in ~/.config/runpod/api_key (chmod 600)")


class RunPod:
    """The RunPod API with one key."""

    def __init__(self, key: str, say: Log = log) -> None:
        self.key = key
        self.say = say

    def _headers(self) -> dict[str, str]:
        # cloudflare in front of the API refuses the default python agent
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json", "User-Agent": "train-model"}

    def request(self, method: str, path: str, body: Mapping[str, JSON] | None = None, timeout: float = 60) -> tuple[int, JSON]:
        """(status, parsed json or text); an HTTP error is returned, not raised. A failed connection (DNS, a timeout) is tried again for about 5 minutes and then
        returned as status 0, so a network blip on this machine does not end a run; a POST is not tried again, as its first try may have created a pod whose answer was lost."""
        call = urllib.request.Request(
            REST + path, method=method, data=json.dumps(body).encode() if body is not None else None, headers=self._headers()
        )
        raw, code = b"", 0
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(call, timeout=timeout) as reply:
                    raw, code = reply.read(), reply.status
                break
            except urllib.error.HTTPError as error:
                raw, code = error.read(), error.code
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if method == "POST" or attempt == RETRIES - 1:
                    return 0, f"{type(error).__name__}: {error}"
                self.say(f"  RunPod API unreachable ({type(error).__name__}), trying again")
                time.sleep(min(10 * 2**attempt, 60))
        try:
            return code, json.loads(raw) if raw else None
        except ValueError:
            return code, raw.decode(errors="replace")[:300]

    def pods(self) -> list[Pod]:
        """Every pod: the listing is paginated, and its pages are followed."""
        found: list[Pod] = []
        cursor = ""
        while True:
            code, listing = self.request("GET", "/pods" + (f"?cursor={cursor}" if cursor else ""))
            pods = listing.get("pods") if isinstance(listing, dict) else None
            if code != 200 or not isinstance(listing, dict) or not isinstance(pods, list):
                raise RuntimeError(f"RunPod: listing pods failed ({code}): {listing}")
            found += [pod_of(p) for p in pods]
            page = listing.get("pagination")
            cursor = string(page.get("nextCursor")) or "" if isinstance(page, dict) and page.get("hasNextPage") else ""
            if not cursor:
                return found

    def pod(self, pod_id: str) -> Pod | None:
        """The pod, or None when RunPod says it is gone; an API hiccup raises."""
        code, pod = self.request("GET", f"/pods/{pod_id}")
        if code == 404 or (isinstance(pod, dict) and pod.get("status") in GONE):
            return None
        if not isinstance(pod, dict):
            raise TypeError(f"RunPod: pod {pod_id} came back as {pod!r} ({code})")
        return pod_of(pod)

    def alive(self, pod_id: str) -> bool:
        """False only when RunPod says the pod is gone; an API hiccup is not."""
        try:
            return self.pod(pod_id) is not None
        except (RuntimeError, TypeError):
            return True

    def teardown(self, run: str) -> bool:
        """Terminate every pod named `run`; True only if a successful listing came back without it."""
        for _ in range(RETRIES):
            try:
                pods = [p for p in self.pods() if p["name"] == run]
            except (RuntimeError, TypeError) as error:
                self.say(f"  teardown: {error}, retrying")
                time.sleep(15)
                continue
            if not pods:
                return True
            for pod in pods:
                self.say(f"  terminating pod {pod['id']}")
                self.request("DELETE", f"/pods/{pod['id']}")
            time.sleep(5)
        return False

    def lowest_price(self, gpu: str, secure: bool) -> tuple[float | None, str | None]:
        """(the list price per hour, the stock level) of one GPU of a type, from the catalog."""
        code, found = self.request("GET", f"/catalog/gpus/{urllib.parse.quote(gpu)}?include=AVAILABILITY&product=POD")
        if code != 200 or not isinstance(found, dict):
            return None, None
        price = found.get("price")
        return num(price.get("secure" if secure else "community")) if isinstance(price, dict) else None, string(found.get("availability"))

    def leftovers(self) -> list[Pod]:
        """The pods of runs (by their names), billing or not."""
        return [p for p in self.pods() if p["name"].startswith(PREFIX)]


class Fetch(TypedDict):
    name: str
    size: int
    stamp: str


def to_fetch(listing: str, seen: Mapping[str, str]) -> list[Fetch]:
    """The files of a pod's `find out -maxdepth 1 -type f -printf '%p %s %T@\\n'` listing (and its run.log) that changed since the last fetch, small and resume files first.
    Only plain names directly in out/ are taken: a name from the pod is never trusted to be a path."""
    todo: list[tuple[int, Fetch]] = []
    for line in listing.splitlines():
        name, size, stamp = line.rsplit(" ", 2)
        safe = name == "run.log" or (name.startswith("out/") and "/" not in name[4:] and name[4:] not in ("", ".", ".."))
        if safe and seen.get(name) != f"{size} {stamp}":
            rank = 0 if int(size) < 1e6 else 1 if "resume" in name else 2 if "best" in name else 3 if "last" in name else 4
            todo.append((rank, {"name": name, "size": int(size), "stamp": f"{size} {stamp}"}))
    return [item for _, item in sorted(todo, key=lambda pair: (pair[0], pair[1]["name"]))]


class Box:
    """ssh into one pod, with a key made for the run."""

    def __init__(self, host: str, keydir: str, user: str = "root", port: int = 22, home: str = "/root", say: Log = log) -> None:
        self.host, self.user, self.port, self.home, self.say = host, user, port, home, say
        # IdentitiesOnly: the agent's other keys would use up the server's authentication attempts; key and known_hosts are per run
        self.options: list[str] = [
            "-i", f"{keydir}/key", "-o", "IdentitiesOnly=yes", "-o", "ForwardAgent=no", "-o", f"UserKnownHostsFile={keydir}/known",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4", "-o", "LogLevel=ERROR",
        ]  # fmt: skip

    @overload
    def ssh(
        self, cmd: str, input: str | None = None, timeout: float = 90, text: Literal[True] = True
    ) -> subprocess.CompletedProcess[str]: ...
    @overload
    def ssh(
        self, cmd: str, input: bytes | None = None, timeout: float = 90, *, text: Literal[False]
    ) -> subprocess.CompletedProcess[bytes]: ...
    def ssh(
        self, cmd: str, input: bytes | str | None = None, timeout: float = 90, text: bool = True
    ) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                ["ssh", "-p", str(self.port), *self.options, f"{self.user}@{self.host}", cmd],
                input=input,
                capture_output=True,
                text=text,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            if text:
                return subprocess.CompletedProcess[str](cmd, 124, "", "timeout")
            return subprocess.CompletedProcess[bytes](cmd, 124, b"", b"timeout")

    def put(self, src: Path | str, dst: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["scp", "-P", str(self.port), *self.options, str(src), f"{self.user}@{self.host}:{dst}"],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )

    def fetch(self, dst: Path | str) -> bool:
        """Copy the results that changed since the last fetch (by size and time), one file at a time with a timeout from its size, each through a temporary name; True when
        everything is copied. All of out/ at once outgrew any fixed timeout: it grows by about 60 MB an epoch (ViT-L) and a slow host sends 0.3 MB/s."""
        listing = self.ssh(
            f"cd {self.home}/job && find out -maxdepth 1 -type f -printf '%p %s %T@\\n'; stat -c 'run.log %s %Y' run.log 2>/dev/null",
            timeout=60,
        )
        if listing.returncode or not listing.stdout.strip():
            self.say(f"  couldn't list the results on the pod ({listing.returncode})")
            return False
        state = Path(dst) / ".fetched.json"
        seen: dict[str, str] = json.loads(state.read_text()) if state.exists() else {}
        for item in to_fetch(listing.stdout, seen):
            got = self.ssh(
                f"head -c {item['size']} {self.home}/job/{shlex.quote(item['name'])}", text=False, timeout=120 + item["size"] // 50_000
            )  # at least 50 kB/s
            if got.returncode or len(got.stdout) != item["size"]:
                self.say(f"  couldn't copy {item['name']} from the pod ({got.returncode}); next time")
                return False
            target = Path(dst) / item["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            part.write_bytes(got.stdout)
            part.replace(target)
            seen[item["name"]] = item["stamp"]
            state.write_text(json.dumps(seen))
        return True

    def cpus(self) -> int:
        """The CPUs this container may use: a pod shows the whole host's cores in nproc, but its cgroup quota is what it gets."""
        out = self.ssh("cat /sys/fs/cgroup/cpu.max 2>/dev/null; nproc").stdout.split()
        try:
            if out and out[0] != "max":
                return max(1, -(-int(out[0]) // int(out[1])))
        except (ValueError, IndexError):
            pass
        return int(out[-1]) if out else 4


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def watchdog(runpod: RunPod, run: str, state: Path, parent: int, deadline: float, say: Log = log) -> None:
    """The detached process of a run: it tears the run's pods down if the process that started it dies without cleaning up, or when the deadline passes. `state` holds `clean` once the run did."""
    while True:
        if state.exists() and state.read_text().strip() == "clean":
            return
        why = "parent died without cleaning up" if not pid_alive(parent) else "deadline passed" if time.time() > deadline else None
        if why:
            say(f"watchdog: {why}, tearing down {run}")
            ok = runpod.teardown(run)
            state.write_text("clean" if ok else "FAILED")
            say("watchdog: " + ("done" if ok else f"COULD NOT DELETE {run}, run: uv run train-model --reap"))
            return
        time.sleep(30)


def reap(runpod: RunPod) -> None:
    """List the leftover pods of runs and delete them."""
    pods = runpod.leftovers()
    if not pods:
        print("nothing to reap")
        return
    for pod in pods:
        print(
            f"  {pod['name']}  {pod.get('costPerHr')}$/h  {pod.get('status')}",
            "  ->",
            "deleted" if runpod.teardown(pod["name"]) else "STILL THERE",
        )
