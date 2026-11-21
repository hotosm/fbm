import tarfile
from pathlib import Path

from finetune.pod_worker import snapshot
from training import job
from training.launch import SRC, bundle


def test_snapshot_contains_results_and_replaces_old_snapshot(tmp_path: Path, monkeypatch: object) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    monkeypatch.chdir(tmp_path)
    result = Path("benchmark/v1.1/results/result.json")
    result.parent.mkdir(parents=True)
    result.write_text("first")
    snapshot()
    result.write_text("second")
    snapshot()
    with tarfile.open("out/finetune.tar") as tar:
        member = tar.extractfile("benchmark/v1.1/results/result.json")
        assert member is not None and member.read() == b"second"
    assert not Path("out/finetune.tmp").exists()


def test_bundle_contains_finetuning_code() -> None:
    import io

    files = job.collect([job.Source(SRC / "finetune", "finetune/")])
    with tarfile.open(fileobj=io.BytesIO(bundle(files))) as tar:
        assert {"finetune/pod_worker.py", "finetune/train.py", "training/hot_worker/model.py"} <= set(tar.getnames())
