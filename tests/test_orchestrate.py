import tarfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from training import job
from training.js import JSON
from training.orchestrate import Attempt, Budget, Chunk, Machine, Plan, Timeline, execute
from training.runpod import PodLost, pod_of, to_fetch


class FakeMachine:
    """A machine whose job ends the way its script says: an exit code, or the machine vanishing."""

    def __init__(self, name: str, outcome: int | None, price: float = 1.0) -> None:
        self.name, self.outcome, self.price_per_hour = name, outcome, price
        self.fetched = 0
        self.started: list[str] = []
        self.restored: Sequence[Path] = ()

    @property
    def id(self) -> str:
        return self.name

    @property
    def gpu(self) -> str:
        return "gpu"

    @property
    def vcpus(self) -> float | None:
        return 8

    @property
    def price(self) -> float:
        return self.price_per_hour

    def cpus(self) -> int:
        return 8

    def alive(self) -> bool:
        return False

    def restore(self, files: Sequence[Path]) -> None:
        self.restored = files

    def start(self, bundle: bytes, script: str, env: str) -> None:
        self.started.append(script)

    def read_log(self, offset: int) -> Chunk | None:
        if self.outcome is None:
            return None
        return Chunk(b"", self.outcome)

    def fetch(self, dst: Path) -> bool:
        self.fetched += 1
        return True


class FakeCloud:
    def __init__(self, machines: list[FakeMachine], teardown_ok: bool = True) -> None:
        self.machines, self.teardown_ok, self.teardowns = machines, teardown_ok, 0

    def start_machine(self) -> Machine:
        return self.machines.pop(0)

    def teardown(self) -> bool:
        self.teardowns += 1
        return self.teardown_ok


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def run(tmp_path: Path, cloud: FakeCloud, max_pods: int = 3, restore: Sequence[Path] = ()) -> tuple[int, int, Timeline]:
    clock = Clock()
    timeline = Timeline(clock)
    plan = Plan(
        "trn-x",
        tmp_path,
        b"",
        "",
        lambda a: f"hours={a.hours_left:.1f} resuming={a.resuming}",
        lambda: restore,
        Budget(8, 5),
        max_pods=max_pods,
    )
    result = execute(cloud, plan, timeline, lambda *_: None, clock, clock.sleep)
    return result.code, result.machines, timeline


def test_a_finished_job_is_collected_and_the_machine_given_back(tmp_path: Path) -> None:
    machine = FakeMachine("a", 0)
    cloud = FakeCloud([machine])
    code, used, _ = run(tmp_path, cloud)
    assert (code, used, machine.fetched) == (0, 1, 1) and cloud.teardowns == 1
    assert (tmp_path / "state").read_text() == "clean"


def test_a_slow_machine_is_replaced_and_the_next_one_continues(tmp_path: Path) -> None:
    slow, good = FakeMachine("slow", 3), FakeMachine("good", 0)
    cloud = FakeCloud([slow, good])
    code, used, timeline = run(tmp_path, cloud, restore=[tmp_path / "resume.pt"])
    assert (code, used) == (0, 2) and good.restored == [tmp_path / "resume.pt"] and "resuming=True" in good.started[0]
    assert [e["event"] for e in timeline.events if e["event"] == "pod_slow"] == ["pod_slow"]
    assert cloud.teardowns == 2  # the slow one, then the last


def test_a_lost_machine_is_replaced(tmp_path: Path) -> None:
    code, used, timeline = run(tmp_path, FakeCloud([FakeMachine("gone", None), FakeMachine("good", 0)]))
    assert (code, used) == (0, 2) and any(e["event"] == "pod_lost" for e in timeline.events)


def test_machines_in_a_row_that_are_slow_fail_the_run_but_still_tear_down(tmp_path: Path) -> None:
    cloud = FakeCloud([FakeMachine(str(i), 3) for i in range(3)])
    code, used, timeline = run(tmp_path, cloud)
    assert code == 1 and used == 3 and any(e["event"] == "failed" for e in timeline.events)
    assert cloud.teardowns >= 3 and (tmp_path / "state").read_text() == "clean"


def test_a_failing_job_keeps_its_exit_code(tmp_path: Path) -> None:
    assert run(tmp_path, FakeCloud([FakeMachine("a", 4)]))[0] == 4


def test_a_teardown_that_is_not_confirmed_is_a_failure_that_says_so(tmp_path: Path) -> None:
    code, _, _ = run(tmp_path, FakeCloud([FakeMachine("a", 0)], teardown_ok=False))
    assert code == 2 and (tmp_path / "state").read_text() == "FAILED"


def test_a_machine_that_is_too_expensive_for_the_budget_is_refused(tmp_path: Path) -> None:
    cloud = FakeCloud([FakeMachine("dear", 0, price=10.0)])
    code, _, _ = run(tmp_path, cloud)
    assert code == 1 and cloud.teardowns == 1


def test_the_budget_is_the_hours_the_money_buys_up_to_the_limit() -> None:
    budget = Budget(8, 5)
    assert budget.hours(None) == 8 and budget.hours(0.5) == 8 and budget.hours(1.0) == pytest.approx(4.75)


def test_stages_run_in_order_a_required_one_ends_the_job_and_the_others_leave_a_status() -> None:
    stages = [job.Stage("train", "t.py", ("a b",), required=True), job.Stage("sweep", "s.py", ("out",), {"K": "v w"})]
    script = job.render(stages)
    assert "if [ $code -ne 0 ]; then echo $code > exit_code; exit $code; fi" in script
    assert "stage sweep env K='v w' uv run --python 3.12 s.py out || true" in script
    assert script.rstrip().endswith("echo 0 > exit_code") and script.index("stage train") < script.index("stage sweep")


def test_statuses_are_read_from_the_files_and_a_stage_that_never_ran_has_failed(tmp_path: Path) -> None:
    (tmp_path / "train.status").write_text("0\n")
    (tmp_path / "sweep.status").write_text("1\n")
    (tmp_path / "predict.status").write_text("junk")
    found = job.statuses(tmp_path)
    assert found == {"train": 0, "sweep": 1}
    stages = [job.Stage(n, "x.py") for n in ("train", "sweep", "predict", "score")]
    assert job.failed(stages, found) == ["sweep", "predict", "score"]


def test_the_pack_holds_the_chosen_files_under_their_job_paths(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("a")
    (tmp_path / "skip.py").write_text("s")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.py").write_text("b")
    files = job.collect([job.Source(tmp_path, "pkg/", recursive=True, skip=("skip.py",))], {"top.txt": tmp_path / "a.py"})
    assert sorted(files) == ["pkg/a.py", "pkg/sub/b.py", "top.txt"]
    path = tmp_path / "x.tar"
    path.write_bytes(job.pack(files))
    with tarfile.open(path) as tar:
        assert sorted(tar.getnames()) == ["pkg/a.py", "pkg/sub/b.py", "top.txt"]


def test_only_plain_names_directly_in_out_are_fetched_and_unchanged_files_are_not() -> None:
    listing = "run.log 5 1.0\nout/a.json 10 2.0\nout/../x 3 1.0\nout/sub/y 3 1.0\nout/resume.pt 5000000 3.0\nout/big.pt 9000000 3.0"
    names = [f["name"] for f in to_fetch(listing, {})]
    assert names == ["out/a.json", "run.log", "out/resume.pt", "out/big.pt"]
    assert [f["name"] for f in to_fetch(listing, {"out/a.json": "10 2.0", "run.log": "5 1.0"})] == ["out/resume.pt", "out/big.pt"]


def test_a_pod_without_an_id_is_an_error_not_an_empty_name() -> None:
    with pytest.raises(TypeError):
        pod_of({"name": "trn-x"})
    assert pod_of({"id": "p", "name": "trn-x"})["ssh_port"] is None


def test_a_pod_is_read_from_the_v2_shape() -> None:
    raw: JSON = {
        "id": "p",
        "name": "trn-x",
        "status": "RUNNING",
        "cost": 0.34,
        "gpu": {"id": "NVIDIA GeForce RTX 4090", "count": 1, "vcpuCount": 16, "memory": 62},
        "ssh": {
            "proxy": {"host": "ssh.runpod.io", "port": 22, "username": "x", "command": ""},
            "direct": {"host": "1.2.3.4", "port": 40022, "username": "root", "command": ""},
        },
    }
    pod = pod_of(raw)
    assert (pod["status"], pod["cost"], pod["vcpus"], pod["ram_gb"], pod["ssh_host"], pod["ssh_port"]) == (
        "RUNNING",
        0.34,
        16,
        62,
        "1.2.3.4",
        40022,
    )


def test_the_ssh_port_falls_back_to_the_runtime_port_mapping_of_port_22() -> None:
    ports: JSON = [
        {"private": 8888, "public": 1, "type": "http", "ip": "9.9.9.9"},
        {"private": 22, "public": 40100, "type": "tcp", "ip": "5.6.7.8"},
    ]
    pod = pod_of({"id": "p", "name": "trn-x", "ssh": {"proxy": None, "direct": None}, "runtime": {"ports": ports}})
    assert (pod["ssh_host"], pod["ssh_port"]) == ("5.6.7.8", 40100)
    assert pod_of({"id": "p", "name": "trn-x", "ssh": {"proxy": None, "direct": None}, "runtime": None})["ssh_host"] == ""


def test_pod_lost_is_an_exception() -> None:
    assert issubclass(PodLost, Exception)


def test_attempt_carries_what_the_script_depends_on() -> None:
    attempt = Attempt(FakeMachine("a", 0), 2.0, True)
    assert attempt.hours_left == 2.0 and attempt.resuming
