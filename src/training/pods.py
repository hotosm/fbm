"""RunPod as the `Cloud` of a run: pods of one GPU type, an ssh key per run, a timer on the pod that deletes it."""

import io
import tarfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from training.js import JSON, dig
from training.orchestrate import Budget, Chunk, Machine, Timeline
from training.runpod import POD_ENV, Box, Log, Pod, RunPod, log, pod_of

PORT_WAIT = 36  # looks (10 s apart) for the ssh port of a new pod: the image is pulled first, and some hosts never finish
CAPACITY_TRIES = 20  # asks for an instance this many times when there is none ...
CAPACITY_WAIT = 180  # ... this many seconds apart
SSH_WAIT = 60  # tries (10 s apart) to get a shell on a pod that has a port
EXIT_MARK = b"@@EXIT:"


@dataclass(frozen=True)
class PodSpec:
    """What a run asks RunPod for."""

    gpus: Sequence[str]  # type ids, tried in this order (one per request: RunPod's v2 API places one GPU type)
    clouds: Sequence[str]  # the cloud of each try at a pod (a pod that gets no ssh port is replaced)
    image: str
    disk_gb: int
    min_vcpus: Sequence[int]  # vCPUs per GPU wanted, the first that has an instance
    min_ram_gb: int
    cuda: Sequence[str]  # CUDA versions the host must support; empty is any
    min_driver: int  # of the GPU driver, as the wheels of the job need it

    def body(self, run: str, public_key: str, cloud: str, gpu: str, vcpus: int) -> dict[str, JSON]:
        """The create request (`POST /v2/pods`) of one pod: one GPU of type `gpu` in `cloud`, on a host with at least `vcpus` vCPUs per GPU."""
        return {
            "name": run,
            "image": self.image,
            "cloud": cloud,
            "gpu": {
                "id": gpu,
                "count": 1,
                "minVcpuCountPerGpu": vcpus,
                "minRamPerGpu": self.min_ram_gb,
                **({"allowedCudaVersions": list(self.cuda)} if self.cuda else {}),
            },
            "disk": self.disk_gb,
            "ports": ["22/tcp"],  # the pod's own sshd (`ssh.direct`), which scp needs
            "env": {"PUBLIC_KEY": public_key},
        }


class RunPodMachine:
    """A running pod, reached over ssh. Implements `orchestrate.Machine`."""

    def __init__(self, runpod: RunPod, pod: Pod, box: Box, gpu: str, say: Log = log) -> None:
        self._runpod, self._pod, self._box, self._gpu, self._say = runpod, pod, box, gpu, say

    @property
    def id(self) -> str:
        return self._pod["id"]

    @property
    def gpu(self) -> str:
        return self._gpu

    @property
    def vcpus(self) -> float | None:
        return self._pod["vcpus"]

    @property
    def price(self) -> float:
        return float(self._pod["cost"] or 0)

    def cpus(self) -> int:
        return self._box.cpus()

    def alive(self) -> bool:
        return self._runpod.alive(self.id)

    def restore(self, files: Sequence[Path]) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for f in files:
                tar.add(f, arcname=f.name)
        r = self._box.ssh("mkdir -p ~/job/out && tar xf - -C ~/job/out", input=buf.getvalue(), text=False, timeout=300)
        if r.returncode:
            raise RuntimeError("copying the resume files to the pod failed")

    def start(self, bundle: bytes, script: str, env: str) -> None:
        shipped = self._box.ssh("mkdir -p ~/job && tar xf - -C ~/job", input=bundle, text=False, timeout=300)
        if shipped.returncode:
            raise RuntimeError(f"copying the code to the pod failed: {shipped.stderr[-200:]!r}")
        for command, content, what in (
            ("cat > ~/job/run.sh", script, "the script"),
            ("umask 077; cat > ~/job/.env", env, "the environment"),
        ):
            written = self._box.ssh(
                command, input=content
            )  # the token goes over ssh into a 0600 file, not into the arguments of the pod create call
            if written.returncode:
                raise RuntimeError(f"writing {what} failed ({written.returncode}): {written.stderr[-200:]}")
        started = self._box.ssh(
            "(cd ~/job && exec setsid nohup bash run.sh) > /dev/null 2>&1 < /dev/null &"
        )  # the redirect is on the whole backgrounded list, or ssh waits for it
        if started.returncode:
            raise RuntimeError(f"starting the job failed ({started.returncode}): {started.stderr[-200:]}")

    def read_log(self, offset: int) -> Chunk | None:
        r = self._box.ssh(
            f"cd ~/job; tail -c +{offset + 1} run.log 2>/dev/null | head -c 200000; echo; echo @@EXIT:$(cat exit_code 2>/dev/null)",
            timeout=60,
            text=False,
        )
        if r.returncode or EXIT_MARK not in r.stdout:
            return None
        body, _, code = r.stdout.rpartition(EXIT_MARK)
        return Chunk(body[:-1], int(code.strip()) if code.strip() else None)  # the lone newline of the `echo`

    def fetch(self, dst: Path) -> bool:
        return self._box.fetch(dst)


class RunPodCloud:
    """The pods of one run. Implements `orchestrate.Cloud`."""

    def __init__(self, runpod: RunPod, run: str, spec: PodSpec, budget: Budget, keydir: str, timeline: Timeline, say: Log = log) -> None:
        self.runpod, self.run, self.spec, self.budget, self.keydir, self.timeline, self.say = (
            runpod,
            run,
            spec,
            budget,
            keydir,
            timeline,
            say,
        )

    def public_key(self) -> str:
        return (Path(self.keydir) / "key.pub").read_text().strip()

    def start_machine(self) -> Machine:
        pod = self._start_pod()
        box, gpu = self._connect(pod)
        self.timeline.mark("setup_done")
        return RunPodMachine(self.runpod, pod, box, gpu, self.say)

    def teardown(self) -> bool:
        return self.runpod.teardown(self.run)

    def create(self, cloud: str) -> tuple[int, JSON]:
        """A pod in `cloud`, with as many vCPUs per GPU as an instance can be found with, of the first GPU type (in order) that has one. A 400 is RunPod
        not placing that GPU there (no capacity); its answer of the last try is returned when none placed."""
        status, reply = 0, None
        for vcpus in self.spec.min_vcpus:
            for gpu in self.spec.gpus:
                body = self.spec.body(self.run, self.public_key(), cloud, gpu, vcpus)
                status, reply = self.runpod.request("POST", "/pods", body, timeout=300)
                if status != 400:
                    return status, reply
            self.say(f"  no {cloud.lower()} instance of these GPUs with {vcpus} vCPU per GPU ({dig(reply, 'detail')})")
        return status, reply

    def _start_pod(self) -> Pod:
        """A pod with an ssh port. When no cloud has an instance of these GPUs, it waits and asks again: the community cloud is often out of the cheap ones for a while."""
        for tried in range(1, CAPACITY_TRIES + 1):
            pod = self._try_clouds()
            if pod is not None:
                return pod
            self.say(f"no instance of these GPUs now: asking again in {CAPACITY_WAIT} s ({tried} of {CAPACITY_TRIES})")
            time.sleep(CAPACITY_WAIT)
        raise RuntimeError(f"no pod with an ssh port could be started in {CAPACITY_TRIES * CAPACITY_WAIT / 60:.0f} min")

    def _try_clouds(self) -> Pod | None:
        """A pod with an ssh port from the first cloud that has an instance (one that gets none in 6 min is deleted and the next cloud tried); None when none has."""
        for cloud in self.spec.clouds:
            status, reply = self.create(cloud)
            if status == 400:
                continue
            if status not in (200, 201) or not isinstance(reply, dict):
                raise RuntimeError(f"RunPod refused the pod ({status}): {reply}")
            pod = pod_of(reply)
            price = float(pod["cost"] or 0)
            self.timeline.mark("pod_created", pod=pod["id"], cloud=cloud, cost_per_hr=price, vcpu=pod["vcpus"], ram_gb=pod["ram_gb"])
            self.say(
                f"pod {pod['id']}: {cloud.lower()} ${price}/h, {pod['vcpus']} vCPU, {pod['ram_gb']} GB RAM, limit now {self.budget.hours(price):.1f} h"
            )
            for _ in range(PORT_WAIT):
                got = self.runpod.pod(pod["id"])
                if got is not None and got["status"] == "RUNNING" and got["ssh_host"] and got["ssh_port"] is not None:
                    return got
                time.sleep(10)
            self.say(f"  pod {pod['id']} got no ssh port in 6 min, replacing it")
            self.timeline.mark("pod_replaced", pod=pod["id"])
            self.runpod.request("DELETE", f"/pods/{pod['id']}")
        return None

    def _connect(self, pod: Pod) -> tuple[Box, str]:
        """Ssh into the pod, check its driver, set its self-delete timer, make sure uv is there; the box and the GPU's name."""
        host, port = pod["ssh_host"], pod["ssh_port"]
        if not host or port is None:
            raise RuntimeError(f"pod {pod['id']} has no ssh endpoint")
        self.say(f"pod up at {host}:{port}")
        self.timeline.mark("pod_ready")
        box = Box(host, self.keydir, port=port, say=self.say)
        for _ in range(SSH_WAIT):
            if box.ssh("true", timeout=30).returncode == 0:
                break
            time.sleep(10)
        else:
            raise RuntimeError("ssh never came up")
        line = box.ssh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader").stdout.strip()
        self.say("GPU: " + line)
        self.timeline.mark("ssh_ready", gpu=line)
        driver = line.rsplit(",", 1)[-1].strip().split(".")[0]
        if not driver.isdigit() or int(driver) < self.spec.min_driver:
            raise RuntimeError(
                f"the pod's driver ({line}) is older than {self.spec.min_driver}, which the CUDA 12.8 wheels need: the pod is deleted, ask again"
            )
        hours = self.budget.hours(float(pod["cost"] or 0))
        has_ctl = box.ssh(POD_ENV + 'command -v runpodctl >/dev/null && test -n "$RUNPOD_POD_ID" -a -n "$RUNPOD_API_KEY"').returncode == 0
        if has_ctl:  # a timer on the pod itself, for the case that this process and its watchdog die (laptop off)
            box.ssh(
                POD_ENV
                + f'setsid nohup bash -c "sleep {int(hours * 3600 + 1800)}; runpodctl remove pod $RUNPOD_POD_ID" > /dev/null 2>&1 < /dev/null &'
            )
            self.say(f"pod-side timer: the pod removes itself after {hours + 0.5:.1f} h at the latest")
        else:
            self.say("WARNING: no runpodctl on the pod, so no pod-side timer; only this process and its watchdog delete the pod")
        installed = box.ssh("command -v uv >/dev/null || pip install -q uv 2>&1 | tail -2; uv --version", timeout=300)
        if installed.returncode:
            raise RuntimeError("couldn't install uv on the pod: " + (installed.stdout + installed.stderr)[-300:])
        return box, line.split(",")[0]
