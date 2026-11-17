from collections.abc import Mapping
from pathlib import Path

from training.js import JSON
from training.orchestrate import Budget, Timeline
from training.pods import PodSpec, RunPodCloud
from training.runpod import RunPod

SPEC = PodSpec(("GPU A", "GPU B"), ("COMMUNITY", "SECURE"), "image", 60, (16, 8), 16, (), 570)


class FakeRunPod(RunPod):
    """Answers each create with 400 (not placed) unless its GPU and vCPUs are `placed`; records the bodies."""

    def __init__(self, placed: tuple[str, str, int] | None) -> None:
        super().__init__("key", say=lambda *_: None)
        self.placed, self.bodies = placed, list[Mapping[str, JSON]]()

    def request(self, method: str, path: str, body: Mapping[str, JSON] | None = None, timeout: float = 60) -> tuple[int, JSON]:
        assert method == "POST" and path == "/pods" and body is not None
        self.bodies.append(body)
        gpu = body["gpu"]
        assert isinstance(gpu, dict)
        if (body["cloud"], gpu["id"], gpu["minVcpuCountPerGpu"]) == self.placed:
            return 201, {"id": "p", "name": "trn-x"}
        return 400, {"title": "Bad Request", "status": 400, "detail": "no capacity"}


def cloud(runpod: RunPod, tmp: Path) -> RunPodCloud:
    (tmp / "key.pub").write_text("ssh-ed25519 AAAA test")
    return RunPodCloud(runpod, "trn-x", SPEC, Budget(8, 5), str(tmp), Timeline(), say=lambda *_: None)


def test_the_body_asks_for_one_gpu_type_in_the_v2_shape() -> None:
    body = SPEC.body("trn-x", "key", "SECURE", "GPU B", 8)
    assert body["image"] == "image" and body["cloud"] == "SECURE" and body["disk"] == 60 and body["ports"] == ["22/tcp"]
    assert body["gpu"] == {"id": "GPU B", "count": 1, "minVcpuCountPerGpu": 8, "minRamPerGpu": 16}
    assert body["env"] == {"PUBLIC_KEY": "key"}


def test_each_gpu_type_is_tried_in_order_before_fewer_vcpus(tmp_path: Path) -> None:
    runpod = FakeRunPod(("COMMUNITY", "GPU B", 8))
    status, _ = cloud(runpod, tmp_path).create("COMMUNITY")
    tried = [(b["gpu"]["id"], b["gpu"]["minVcpuCountPerGpu"]) for b in runpod.bodies if isinstance(b["gpu"], dict)]
    assert status == 201 and tried == [("GPU A", 16), ("GPU B", 16), ("GPU A", 8), ("GPU B", 8)]


def test_no_placement_returns_the_last_400(tmp_path: Path) -> None:
    runpod = FakeRunPod(None)
    status, reply = cloud(runpod, tmp_path).create("SECURE")
    assert status == 400 and len(runpod.bodies) == 4 and isinstance(reply, dict) and reply["detail"] == "no capacity"
