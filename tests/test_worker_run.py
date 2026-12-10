import json
from dataclasses import replace
from pathlib import Path
from typing import Protocol, TypedDict, Unpack

import pytest
import torch
from hot_worker import recipe
from hot_worker.cli import train
from hot_worker.config import ENCODER_DIM, ENCODER_TAPS, Config
from hot_worker.data import SHARP, Tiles, WindowedTiles, load_split, load_windowed
from hot_worker.model import FUSED_DIMS, Decoder, Networks
from hot_worker.runlog import RunLog
from hot_worker.trainer import SlowHost, Trainer, seed_everything
from worker_data import (
    SIZE,
    TILE,
    FakeConvNet,
    FakeVit,
    StoredLabel,
    solid,
    write_split,
    write_tiles,
)

EXPECTED_FILES = {
    "dinov3_decoder_last.pt", "dinov3_decoder_best.pt", "dinov3_encoder_best.pt", "metrics.json", "loss_history.json", "resume.pt", "pq_sweep_weighted.json", "perf.jsonl",
}  # fmt: skip


@pytest.fixture(autouse=True)
def _the_fake_vit_sees_the_tile_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipe, "VIT_INPUT_PX", 0)  # FakeVit makes cfg.grid tokens a side; the recipe's 512 would give it four times as many


def splits(cfg: Config) -> tuple[WindowedTiles, Tiles, Tiles]:
    return load_windowed(cfg, recipe.TRAIN_SPLIT), load_split(cfg, recipe.VAL_SPLIT), load_split(cfg, recipe.TEST_SPLIT)


class RunChanges(TypedDict, total=False):
    """The settings of Config that the tests of a run change."""

    epochs: int
    resume: bool
    min_sps: float
    batch_size: int
    context: str | None
    sharp_share: float
    max_angle: float


class MakeRun(Protocol):
    def __call__(self, **changes: Unpack[RunChanges]) -> tuple[Config, Networks, RunLog]: ...


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[MakeRun, Path]:
    monkeypatch.setattr(recipe, "WARMUP_STEPS", 1)
    write_split(tmp_path / "data", "train", tiles=8)
    write_split(tmp_path / "data", "validation", tiles=4)
    write_split(tmp_path / "data", "test", tiles=3)
    out = tmp_path / "out"
    out.mkdir()

    def make(**changes: Unpack[RunChanges]) -> tuple[Config, Networks, RunLog]:
        settings = Config(
            dataset=str(tmp_path / "data"), work=tmp_path / "work", out=out, img_size=SIZE, batch_size=4, procs=2,
            device="cpu", epochs=2,
            context=None,
        )  # fmt: skip
        cfg = replace(settings, **changes)
        seed_everything(0)
        nets = Networks(cfg, torch.device("cpu"), FakeVit(cfg.grid), FakeConvNet(), Decoder(dim=FUSED_DIMS, normalise=True), compiled=False)
        return cfg, nets, RunLog(out)

    return make, out


def test_a_run_writes_its_files_and_the_metrics_of_the_best_epoch(setup: tuple[MakeRun, Path]) -> None:
    make, out = setup
    cfg, nets, log = make()
    train(cfg, log, nets, *splits(cfg))
    assert {p.name for p in out.iterdir()} == EXPECTED_FILES
    history = json.loads((out / "loss_history.json").read_text())
    assert len(history["train_loss"]) == len(history["val_loss"]) == 2 and all(v > 0 for v in history["train_loss"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["epoch"] in (1, 2) and metrics["panoptic"]["pq"] == max(history["val_pq"])  # the best epoch is the one with the highest panoptic quality
    assert {"interior", "vector", "loss_parts", "timing", "panoptic", "panoptic_tuned_weighted"} <= metrics.keys()
    weighted = metrics["panoptic_tuned_weighted"]
    assert {"thresholds", "tuned_on", "checked_on"} <= weighted.keys() and {"defaults", "tuned"} <= weighted["checked_on"].keys()
    kinds = {json.loads(line)["kind"] for line in (out / "perf.jsonl").read_text().splitlines()}
    assert {"epoch", "tune"} <= kinds


def test_the_best_epoch_is_chosen_on_the_validation_split_and_the_test_split_is_scored_with_it(setup: tuple[MakeRun, Path]) -> None:
    make, out = setup
    cfg, nets, log = make()
    train_tiles, val_tiles, test_tiles = splits(cfg)
    assert (len(val_tiles), len(test_tiles)) == (4, 3)
    train(cfg, log, nets, train_tiles, val_tiles, test_tiles)
    metrics = json.loads((out / "metrics.json").read_text())
    test = metrics["test"]
    assert test["epoch"] == metrics["epoch"] and test["tiles"] == 3 and test["loss"] > 0
    assert {"panoptic", "panoptic_tuned"} <= test.keys()
    assert test["panoptic_tuned"]["thresholds"] == metrics["panoptic_tuned_weighted"]["thresholds"]


def test_a_run_learns_something(setup: tuple[MakeRun, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipe, "LEARNING_RATE", 3e-3)  # a higher rate than the recipe's, to see it in four epochs of a few tiles
    make, out = setup
    cfg, nets, log = make(epochs=4)
    train(cfg, log, nets, *splits(cfg))
    history = json.loads((out / "loss_history.json").read_text())
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_the_best_epoch_has_the_highest_panoptic_quality_and_a_run_stops_when_it_stops_improving(
    setup: tuple[MakeRun, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hot_worker.validate import Metrics, Validator

    monkeypatch.setattr(recipe, "PATIENCE", 2)
    quality = iter([0.40, 0.55, 0.50, 0.52, 0.9])  # the highest at epoch 2, then two epochs without a new one: the 0.9 is never reached
    losses = iter([1.0, 2.0, 0.1, 0.1, 0.1])  # the loss is lowest at epoch 3: it does not choose
    validate = Validator.run

    def run(self: Validator, tiles: Tiles) -> tuple[float, Metrics]:
        metrics = validate(self, tiles)[1]
        metrics["panoptic"]["pq"] = next(quality)
        return next(losses), metrics

    monkeypatch.setattr(Validator, "run", run)
    make, out = setup
    cfg, nets, log = make(epochs=5)
    train(cfg, log, nets, *splits(cfg))
    assert json.loads((out / "loss_history.json").read_text())["val_pq"] == [0.40, 0.55, 0.50, 0.52]
    assert json.loads((out / "metrics.json").read_text())["epoch"] == 2  # the best epoch, not the last nor the one with the lowest loss


def test_a_run_can_be_resumed_where_it_stopped(setup: tuple[MakeRun, Path]) -> None:
    make, out = setup
    cfg, nets, log = make(epochs=1)
    train(cfg, log, nets, *splits(cfg))
    cfg, nets, log = make(epochs=2, resume=True)
    train(cfg, log, nets, *splits(cfg))
    assert len(json.loads((out / "loss_history.json").read_text())["val_loss"]) == 2 and (out / "resume.pt").exists()


def test_a_machine_that_is_too_slow_is_given_up_on(setup: tuple[MakeRun, Path]) -> None:
    make, _ = setup
    cfg, nets, log = make(min_sps=1e9, batch_size=1, epochs=1)  # 150 steps of one tile each are needed to judge the speed
    write_split(cfg.out.parent / "data", "train", tiles=160)
    with pytest.raises(SlowHost):
        train(cfg, log, nets, *splits(cfg))


def test_the_weights_are_those_of_the_decoder(setup: tuple[MakeRun, Path]) -> None:
    make, out = setup
    cfg, nets, log = make(epochs=1)
    train(cfg, log, nets, *splits(cfg))
    saved = torch.load(out / "dinov3_decoder_last.pt")
    assert saved.keys() == Decoder(dim=FUSED_DIMS, normalise=True).state_dict().keys()
    assert torch.load(out / "dinov3_encoder_best.pt").keys() == FakeConvNet().state_dict().keys()  # the ConvNeXt's, which the decoder needs


def test_the_convnext_is_trained_with_its_share_of_the_learning_rate_and_the_vit_is_not(
    setup: tuple[MakeRun, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recipe, "ENCODER_LR_SCALE", 0.25)
    make, _ = setup
    cfg, nets, log = make(epochs=1)
    before = {k: v.clone() for k, v in nets.convnext.state_dict().items()}
    vit_before = {k: v.clone() for k, v in nets._vit.state_dict().items()}  # pyright: ignore[reportPrivateUsage]  # the frozen one is not exposed
    from hot_worker.augment import Augment
    from hot_worker.loss import Loss
    from hot_worker.validate import Validator

    loss = Loss()
    trainer = Trainer(cfg, nets, loss, Augment(nets.device, compiled=False), Validator(cfg, nets, loss, log), *splits(cfg), log)
    decoder_group, convnext_group = trainer.optimizer.param_groups
    assert convnext_group["lr"] == pytest.approx(0.25 * decoder_group["lr"]) and convnext_group["scale"] == 0.25
    trainer._train_epoch(0, 0)  # pyright: ignore[reportPrivateUsage]  # the epoch loop is what is measured, without a run around it
    assert convnext_group["lr"] == pytest.approx(0.25 * decoder_group["lr"])  # on the same schedule, after the steps too
    assert any(not torch.equal(before[k], v) for k, v in nets.convnext.state_dict().items())
    assert all(torch.equal(vit_before[k], v) for k, v in nets._vit.state_dict().items())  # pyright: ignore[reportPrivateUsage]


def test_the_validation_scores_the_panoptic_quality_at_the_settings_of_the_recipe(setup: tuple[MakeRun, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Sequence

    from hot_worker.loss import Loss
    from hot_worker.metrics import Job, PanopticPool
    from hot_worker.validate import Validator

    monkeypatch.setitem(recipe.VALIDATION_SETTINGS, "footprint_interior", 0.37)
    scored: set[float] = set()
    submit = PanopticPool.submit

    def spy(self: PanopticPool, jobs: Sequence[Job]) -> object:
        scored.update(job[3].thresholds()["footprint_interior"] for job in jobs)
        return submit(self, jobs)

    monkeypatch.setattr(PanopticPool, "submit", spy)
    make, _ = setup
    cfg, nets, log = make()
    Validator(cfg, nets, Loss(), log).run(load_split(cfg, recipe.VAL_SPLIT))
    assert scored == {0.37}  # not the default of the watershed


def test_a_run_starts_from_the_decoder_it_is_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hot_worker import checkpoint

    published = Decoder(dim=FUSED_DIMS, normalise=True)
    torch.save(published.state_dict(), tmp_path / "decoder.pt")
    asked: list[tuple[str, str]] = []

    def download(repo: str, name: str) -> str:
        asked.append((repo, name))
        return str(tmp_path / "decoder.pt")

    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    new = Decoder(dim=FUSED_DIMS, normalise=True)
    checkpoint.load_published_decoder(new, "LundAISociety/hot-models/v1.1-b/decoder.pt", torch.device("cpu"))
    assert asked == [("LundAISociety/hot-models", "v1.1-b/decoder.pt")]
    assert all(torch.equal(v, published.state_dict()[k]) for k, v in new.state_dict().items())


def test_a_run_with_another_conv_encoder_keeps_the_projections_of_its_maps_new(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hot_worker import checkpoint
    from hot_worker.model import CONV_MAPS

    others = (5, 7, 11, 3)  # the channels of another encoder's four maps
    published = Decoder(dim=(others[0], *(ENCODER_DIM,) * len(ENCODER_TAPS), *others[1:]), normalise=True)
    torch.save(published.state_dict(), tmp_path / "decoder.pt")

    def download(repo: str, name: str) -> str:
        return str(tmp_path / "decoder.pt")

    monkeypatch.setattr(checkpoint, "hf_hub_download", download)
    new = Decoder(dim=FUSED_DIMS, normalise=True)
    before = {k: v.clone() for k, v in new.state_dict().items()}
    checkpoint.load_published_decoder(new, "LundAISociety/hot-models/v1.1-d/stage1/decoder.pt", torch.device("cpu"), CONV_MAPS)
    for key, value in new.state_dict().items():
        part, index = key.split(".")[0], key.split(".")[1]
        own = part in ("projections", "input_norms") and index.isdigit() and int(index) in CONV_MAPS
        assert torch.equal(value, before[key] if own else published.state_dict()[key]), key  # the conv maps' own, the rest the published one's


def test_the_trainer_reports_its_loss_as_a_float(setup: tuple[MakeRun, Path]) -> None:
    make, _ = setup
    cfg, nets, log = make()
    from hot_worker.augment import Augment
    from hot_worker.loss import Loss
    from hot_worker.validate import Validator

    train_tiles, val_tiles, test_tiles = splits(cfg)
    loss = Loss()
    trainer = Trainer(cfg, nets, loss, Augment(nets.device, compiled=False), Validator(cfg, nets, loss, log), train_tiles, val_tiles, test_tiles, log)
    stats = trainer._train_epoch(0, 0)  # pyright: ignore[reportPrivateUsage]  # the epoch loop is what is measured, without a run around it
    assert stats.steps == 2 and stats.seen == 8 and stats.loss > 0 and stats.samples_per_s > 0


def test_a_run_with_project_weights_and_a_context_trains_on_both(setup: tuple[MakeRun, Path], capfd: pytest.CaptureFixture[str]) -> None:
    make, out = setup
    data = out.parent / "data"
    write_split(data, "train", tiles=8, project_id=3)
    rows: list[tuple[int, int, int, bytes, list[StoredLabel]]] = [(3, TILE[0] + i, TILE[1], solid((10 * i, 100, 200), SHARP), []) for i in range(8)]  # the sharp images of the tiles
    write_tiles(out.parent / "context", "train", rows)
    (data / "manifest.json").write_text(json.dumps({"projects": {"3": {"name": "n", "weight": 0.3}}}))
    cfg, nets, log = make(context=str(out.parent / "context"), sharp_share=1.0, epochs=1, max_angle=40.0)
    train(cfg, log, nets, *splits(cfg))
    assert json.loads((out / "loss_history.json").read_text())["train_loss"][0] > 0 and (out / "metrics.json").exists()
    printed = capfd.readouterr().out
    assert "sharp images: 8 of 8 training tiles have one (100.0%)" in printed
    assert "project weights: 1 projects count for less (8 of 8 tiles)" in printed
