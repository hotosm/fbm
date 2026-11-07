import json
from pathlib import Path

import pytest
import torch
from hot_worker import recipe
from hot_worker.checkpoint import History, load_resume, save_epoch
from hot_worker.config import Config, parse_args
from hot_worker.data import load_windowed
from hot_worker.hardware import gpu_stats, host_stats, memory_limit
from hot_worker.runlog import RunLog
from postprocess_vector import Settings
from torch import nn

from predictions.watersheds import Vector


def test_the_defaults_of_the_command_line_are_those_of_the_config() -> None:
    cfg = parse_args(["some/dataset"])
    assert cfg == Config(dataset="some/dataset", procs=cfg.procs)
    assert cfg.img_size == 256 and cfg.torch_device.type in ("cpu", "cuda")


def test_the_defaults_are_the_recipe_of_the_best_model() -> None:
    cfg = parse_args(["d"])
    assert (recipe.LR_SCHEDULE, recipe.LEARNING_RATE, cfg.ignore, recipe.TRAIN_SPLIT) == ("cosine", 1e-3, True, "train")
    assert cfg.context == "LundAISociety/hot-building-segmentation-highres"


def test_none_and_no_turn_the_defaults_off() -> None:
    cfg = parse_args(["d", "--context", "none", "--revision", "None", "--no-ignore"])
    assert (cfg.context, cfg.revision, cfg.ignore) == (None, None, False)


def test_the_command_line_sets_the_config() -> None:
    cfg = parse_args(["d", "--epochs", "3", "--img-size", "512", "--resume", "--out", "somewhere"])
    assert (cfg.epochs, cfg.img_size, cfg.resume) == (3, 512, True)
    assert str(cfg.out) == "somewhere"


def test_an_image_size_that_is_not_a_multiple_of_the_stride_of_the_encoder_is_refused() -> None:
    with pytest.raises(ValueError, match="divisible"):
        Config(dataset="d", img_size=240)  # a multiple of 16, the stride of the ViT, but not of 32
    with pytest.raises(ValueError, match="vit-size"):
        Config(dataset="d", vit_size=48)


def test_the_log_writes_one_json_line_per_measurement(tmp_path: Path) -> None:
    log = RunLog(tmp_path)
    log.perf(kind="train", step=50)
    log.perf(kind="epoch", epoch=1)
    lines = [json.loads(line) for line in (tmp_path / "perf.jsonl").read_text().splitlines()]
    assert [line["kind"] for line in lines] == ["train", "epoch"] and all("t" in line for line in lines)


def test_the_machine_stats_are_empty_or_numbers_on_a_cpu() -> None:
    cpu = torch.device("cpu")
    assert gpu_stats(cpu) == {}
    assert {"load1", "main_rss_mb"} <= host_stats(cpu).keys()
    assert memory_limit() > 1 << 20


def test_a_saved_epoch_can_be_resumed(tmp_path: Path) -> None:
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch types Optimizer.step's closure as Unknown
    history = History(train_loss=[3.0], val_loss=[2.5], val_pq=[0.1], samples_per_s=[10.0])
    save_epoch(tmp_path, 1, model, optimizer, history, best={"epoch": 1, "val_loss": 2.5}, step=1734)
    assert {p.name for p in tmp_path.iterdir()} == {
        "dinov3_decoder_last.pt", "epoch1.pt", "dinov3_decoder_best.pt", "metrics.json", "loss_history.json", "resume.pt",
    }  # fmt: skip

    fresh = nn.Linear(3, 2)
    epoch, step, restored = load_resume(tmp_path, fresh, torch.optim.Adam(fresh.parameters()), torch.device("cpu"))
    assert epoch == 1 and step == 1734 and restored == history
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), fresh.parameters(), strict=True))


def test_an_epoch_that_is_not_the_best_leaves_the_best_files_alone(tmp_path: Path) -> None:
    model = nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters())
    save_epoch(tmp_path, 2, model, optimizer, History(), best=None, step=0)
    assert not (tmp_path / "dinov3_decoder_best.pt").exists() and not (tmp_path / "metrics.json").exists()
    assert (tmp_path / "epoch2.pt").exists() and (tmp_path / "resume.pt").exists()


def test_a_loss_history_from_before_the_schedule_is_read(tmp_path: Path) -> None:
    (tmp_path / "loss_history.json").write_text(
        json.dumps({"train_loss": [1.0], "val_loss": [2.0], "val_pq": [0.5], "samples_per_s": [9.0]})
    )
    assert History.read(tmp_path / "loss_history.json").lr == []


@pytest.mark.parametrize("flag", ["--profile", "--no-image-skips", "--val-frac", "--pq-thresh"])
def test_a_flag_that_was_removed_is_refused(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["d", flag])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_the_config_can_be_read_without_torch() -> None:
    import subprocess
    import sys

    code = "import sys; sys.path[:0] = ['src/training']; from hot_worker.config import parse_args; parse_args(['d']); assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_every_flag_has_a_help_and_the_help_can_be_printed(capsys: pytest.CaptureFixture[str]) -> None:
    from dataclasses import fields

    assert all("help" in f.metadata for f in fields(Config))
    with pytest.raises(SystemExit) as stop:
        parse_args(["--help"])
    assert stop.value.code == 0 and "--max-angle" in capsys.readouterr().out


def test_the_validation_and_test_splits_are_never_trained_on() -> None:
    cfg = parse_args(["d"])
    for split in ("validation", "test", "train+validation", "train+validation+test"):
        with pytest.raises(ValueError, match="only the 'train' split"):
            load_windowed(cfg, split)


def test_the_config_of_a_finished_run_is_read_back_from_its_config_json() -> None:
    from dataclasses import asdict

    from hot_worker.config import Config, from_saved

    config = Config(dataset="somewhere", seed=3, img_size=512, context=None, ignore=False)
    assert from_saved({**asdict(config), "encoder": "ignored"}) == config


def test_the_settings_of_the_strided_sweep_are_given_in_px_of_the_models_own_maps() -> None:
    found = {
        "footprint_interior": 0.78,
        "footprint_border": 0.01,
        "flow_steps": 104,
        "flow_min_px": 12,
        "min_instance_area": 400,
        "keep_max_area": 600,
    }
    own = Vector().in_model_px(found, 256, 512)  # the sweep scored 512 px maps of a model that sees 256 px
    assert own == {
        "footprint_interior": 0.78,
        "footprint_border": 0.01,
        "flow_steps": 52,
        "flow_min_px": 3,
        "min_instance_area": 100,
        "keep_max_area": 150,
    }
    used = Settings.from_pairs([f"{name}={value}" for name, value in own.items()]).scaled(
        512, 256
    )  # what the model does with `--threshold`
    assert (used.flow_steps, used.flow_min_px, used.min_instance_area, used.keep_max_area) == (
        104,
        12,
        400,
        600,
    ) and used.footprint_interior == 0.78
