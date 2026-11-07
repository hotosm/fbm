"""Run a job on rented machines, and always give them back.

`execute` asks a `Cloud` for a machine, ships the job to it, streams its log, copies the results off and tears the machine down, whatever happens. A machine that trains too slowly,
or disappears, is replaced (up to `Plan.max_pods` in a row) and the job goes on from the last finished epoch. Nothing here knows about RunPod, ssh or what the job is: the
`Cloud` and the `Machine` it hands out are protocols, which is how this is tested without renting anything.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from training.js import JSON
from training.runpod import Log, PodLost, log

LOG_POLL = 20  # seconds between looks at the log of the job
SILENCE = 1800  # seconds without an answer from the machine after which the run gives up on it
LOST_AFTER = 120  # seconds without an answer after which the cloud is asked whether the machine still exists
COST_EVERY = 300  # seconds between cost lines in the log
MIN_HOURS = 0.5  # of a pod's time that is left to run a job in


@dataclass(frozen=True)
class Budget:
    """What a run may spend: the longest it may take and the dollars."""

    max_hours: float
    dollars: float

    def hours(self, price: float | None) -> float:
        """The hours a machine at `price` per hour can be used for within the budget (a quarter hour is kept for collecting the results)."""
        return min(self.max_hours, self.dollars / price - 0.25) if price else self.max_hours


@dataclass(frozen=True)
class Chunk:
    """What the job has written to its log since an offset, and its exit code once it has one."""

    text: bytes
    exit_code: int | None


class Machine(Protocol):
    """A rented machine the job runs on."""

    @property
    def id(self) -> str: ...
    @property
    def gpu(self) -> str: ...
    @property
    def vcpus(self) -> float | None: ...
    @property
    def price(self) -> float:
        """Dollars per hour."""
        ...

    def cpus(self) -> int:
        """The CPUs the job may use."""
        ...

    def alive(self) -> bool: ...
    def restore(self, files: Sequence[Path]) -> None:
        """Put files into the job's `out/`, to continue a run there."""
        ...

    def start(self, bundle: bytes, script: str, env: str) -> None:
        """Ship the code, write the script and the environment file, and start the script in the background."""
        ...

    def read_log(self, offset: int) -> Chunk | None:
        """The log from `offset` on, or None when the machine did not answer."""
        ...

    def fetch(self, dst: Path) -> bool:
        """Copy the results that are new to `dst`; True when everything is there."""
        ...


class Cloud(Protocol):
    """Where machines come from."""

    def start_machine(self) -> Machine:
        """A machine that is ready for a job. Raises when none can be had."""
        ...

    def teardown(self) -> bool:
        """Give back every machine of the run; True only when that is confirmed."""
        ...


class Timeline:
    """What happened in a run and when, written next to the results."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self.started = clock()
        self.events: list[dict[str, JSON]] = []

    def mark(self, what: str, **details: JSON) -> None:
        self.events.append({"event": what, "t": round(self.clock() - self.started, 1), **details})


@dataclass(frozen=True)
class Attempt:
    """One try on one machine."""

    machine: Machine
    hours_left: float
    resuming: bool


@dataclass(frozen=True)
class Plan:
    """Everything a run needs except the cloud."""

    run: str
    outdir: Path
    bundle: bytes
    env: str  # the job's environment file
    script_for: Callable[
        [Attempt], str
    ]  # the shell script of an attempt (the arguments of the training depend on the machine and the hours left)
    restore_from: Callable[[], Sequence[Path]]  # files of an earlier attempt or run to continue from; empty to start fresh
    budget: Budget
    max_pods: int = 3  # machines one run may use: a slow or vanished one is replaced
    slow_exit: int = 3  # the exit code of a job that finds its machine too slow
    price: float | None = None  # per hour, when known before a machine is rented


@dataclass(frozen=True)
class Result:
    code: int
    machines: int


def cost(price: float, since: float, now: float) -> str:
    return f"${(now - since) / 3600 * price:.2f} ({(now - since) / 60:.0f} min)"


def stream(
    machine: Machine, plan: Plan, hours: float, started: float, clock: Callable[[], float], sleep: Callable[[float], None], say: Log
) -> int:
    """Follow the log of the job until it exits; its exit code. The results are copied after every finished epoch, so a lost machine costs one epoch at most."""
    offset, last_ok, last_cost = 0, clock(), 0.0
    while True:
        chunk = machine.read_log(offset)
        if chunk is not None:
            last_ok = clock()
            offset += len(chunk.text)
            if chunk.text.strip():
                print(chunk.text.decode(errors="replace").rstrip("\n"), flush=True)
            if b"] saved epoch" in chunk.text:
                machine.fetch(plan.outdir)
            if chunk.exit_code is not None:
                say(f"the job exited with {chunk.exit_code}")
                return chunk.exit_code
        elif clock() - last_ok > LOST_AFTER and not machine.alive():
            raise PodLost("the machine no longer exists")
        elif clock() - last_ok > SILENCE:
            raise RuntimeError("lost the machine for 30 min")
        if clock() - last_cost > COST_EVERY:
            say(f"--- running {cost(machine.price, started, clock())} ---")
            last_cost = clock()
        if clock() - started > hours * 3600:
            raise RuntimeError(f"the {hours:.1f} h limit reached")
        sleep(LOG_POLL)


def execute(
    cloud: Cloud,
    plan: Plan,
    timeline: Timeline,
    say: Log = log,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> Result:
    """Run the plan. The results are copied off the machine and the machines given back whatever happens; `state` in the output folder says whether they were."""
    started = clock()
    code: int | None = 1
    machine: Machine | None = None
    used = 0
    price = plan.price or 0.0
    try:
        timeline.mark("create_pod")
        for _ in range(plan.max_pods):
            machine = cloud.start_machine()
            used += 1
            price = machine.price
            hours = plan.budget.hours(price)
            if hours < MIN_HOURS:
                raise RuntimeError(f"${price}/h leaves under {MIN_HOURS * 60:.0f} min of the ${plan.budget.dollars:.0f} budget")
            resuming = bool(plan.restore_from())
            if resuming:
                machine.restore(plan.restore_from())
                say("continuing from the last finished epoch of the earlier machine")
            attempt = Attempt(machine, max(hours - (clock() - started) / 3600, MIN_HOURS), resuming)
            machine.start(plan.bundle, plan.script_for(attempt), plan.env)
            say("the job started; streaming its log (the cost is an estimate from the on-demand price)")
            try:
                code = stream(machine, plan, hours, started, clock, sleep, say)
            except PodLost as lost:
                say(f"{lost}: replacing it")
                timeline.mark("pod_lost", pod=machine.id)
                code = None
            if code is not None and code != plan.slow_exit:
                break
            if code == plan.slow_exit:
                say("this machine is slow: replacing it")
                timeline.mark("pod_slow", pod=machine.id)
            cloud.teardown()
            machine = None
        else:
            code = 1  # not the slow-machine code: the run is over
            raise RuntimeError(f"{plan.max_pods} machines in a row were slow or lost")
        timeline.mark("job_done", code=code)
    except BaseException as error:  # noqa: BLE001  # any failure, ^C included: the machines still have to be given back
        say(f"FAILED: {type(error).__name__}: {error}")
        code = code if code not in (0, None) else 1
        timeline.mark("failed", error=f"{type(error).__name__}: {error}"[:300])
    finally:
        if machine is not None:
            say("collecting results")
            for _ in range(3):
                if machine.fetch(plan.outdir):
                    break
        say("tearing down")
        ok = cloud.teardown()
        timeline.mark("torn_down", ok=ok)
        plan.outdir.mkdir(parents=True, exist_ok=True)
        (plan.outdir / "state").write_text("clean" if ok else "FAILED")
        if not ok:
            say(
                f"!!! COULD NOT CONFIRM DELETION of {plan.run}. Billing continues until it is gone. Run: uv run train-model --reap  (or open the RunPod console) !!!"
            )
            code = code or 2
        else:
            say(f"{plan.run} deleted")
        say(f"estimated cost {cost(price, started, clock())}  (${price}/h; actual billing may differ)")
    return Result(code if code is not None else 1, used)


def write_timeline(plan: Plan, timeline: Timeline, header: Mapping[str, JSON]) -> None:
    (plan.outdir / "timeline.json").write_text(json.dumps({"run": plan.run, **header, "events": timeline.events}, indent=1))
