import argparse
from typing import Self

import numpy as np
import pytest
from numpy.typing import NDArray

from predictions.format import SIZE
from predictions.model import Instances, Maps, Prediction, PredictionModel, add_threshold_argument, register, thresholds_of
from predictions.watersheds import Distance, Edt
from training import ship


class Files:
    """The part of the hub's API that `catalogue` uses."""

    def __init__(self, files: list[str]) -> None:
        self.files = files

    def list_repo_files(self, repo_id: str) -> list[str]:
        return self.files


def test_the_catalogue_is_the_references_first_then_ours_with_the_newest_recipes_first() -> None:
    files = [
        "unet/model.json",
        "hotv5/decoder.pt",
        "asym/decoder.pt",
        "v0.0/decoder.pt",
        "v1.0-a/decoder.pt",
        "v0.4/decoder.pt",
        "v1.0/decoder.pt",
    ]
    assert list(ship.catalogue(Files(files))) == ["unet", "hotv5", "asym", "v1.0", "v1.0-a", "v0.0", "v0.4"]


def test_a_reference_without_weights_in_the_model_repo_is_left_out_until_it_has_them() -> None:
    names = list(ship.catalogue(Files(["unet/model.json", "v0.0/decoder.pt"])))
    assert names == ["unet", "v0.0"]


@register
class Fake(PredictionModel):
    key = "fake-for-ship"
    channels = ("mask",)

    def __init__(self, pairs: list[str]) -> None:
        self.pairs = pairs

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        add_threshold_argument(parser)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(args.threshold)

    def load(self, device: str | None = None) -> None: ...

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        raise NotImplementedError

    def instances(self, maps: Maps) -> Instances:
        raise NotImplementedError

    def provenance(self) -> dict[str, str]:
        return {}


def test_a_sources_model_takes_the_settings_a_sweep_found_as_thresholds() -> None:
    source = ship.Reference("fake", Fake.key, (), "v0.0")
    model = source.model({"a": 1.5, "b": 3})
    assert isinstance(model, Fake) and model.pairs == ["a=1.5", "b=3"]
    other = source.model()
    assert isinstance(other, Fake) and other.pairs == []


def test_thresholds_are_read_by_lower_case_name() -> None:
    assert thresholds_of(["Mask_Thresh=0.6", " seed_edt = 0.4"]) == {"mask_thresh": 0.6, "seed_edt": 0.4}


@pytest.mark.parametrize("watershed", [Distance(), Edt()])
def test_the_references_watersheds_keep_the_settings_of_the_model_at_the_size_of_its_maps(watershed: Distance | Edt) -> None:
    assert watershed.at_size(SIZE) is watershed
    with pytest.raises(ValueError, match="256"):
        watershed.at_size(512)
    changed = watershed.with_settings({watershed.tunable[0]: 0.6})
    assert changed.thresholds()[watershed.tunable[0]] == 0.6 and watershed.thresholds() != changed.thresholds()
    assert watershed.in_model_px({"x": 1.0}, SIZE, SIZE) == {"x": 1.0}


def blobs() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Two squares that touch, as the mask and a distance that peaks in the middle of each."""
    mask = np.zeros((64, 64), np.float32)
    mask[16:48, 8:56] = 0.9
    distance = np.zeros((64, 64), np.float32)
    for centre in (20, 44):
        y, x = np.mgrid[:64, :64]
        distance = np.maximum(distance, np.clip(1 - np.hypot(y - 32, x - centre) / 14, 0, 1).astype(np.float32))
    return mask, distance


def test_the_edt_watershed_splits_two_touching_buildings_at_the_dip_of_the_distance() -> None:
    pytest.importorskip("skimage")
    mask, distance = blobs()
    labels = Edt().instances(np.stack([mask, distance, np.zeros_like(mask)]))
    assert set(np.unique(labels)) == {0, 1, 2} and labels[32, 20] != labels[32, 44]


def test_the_distance_watershed_splits_them_and_a_tile_without_buildings_has_none() -> None:
    pytest.importorskip("skimage")
    mask, distance = blobs()
    maps = np.stack([mask, np.zeros_like(mask), distance])  # the distance is stored as (d + 1) / 2
    stored = np.stack([mask, np.zeros_like(mask), (distance + 1) / 2]).astype(np.float32)
    labels = Distance().with_settings({"seed_min_distance": 8, "h_maxima_depth": 0.05}).instances(stored)
    assert labels[32, 20] != labels[32, 44] and labels[32, 20] > 0 and maps.shape == stored.shape
    assert Distance().instances(np.zeros((3, 64, 64), np.float32)).max() == 0


def test_the_pod_takes_the_models_from_the_last_of_the_catalogue_and_leaves_what_is_shipped_or_skipped() -> None:
    from training.ship_pod import pending, stages

    available = ["unet", "v1.0", "v1.0-a", "v1.0-b", "v0.0"]
    assert pending(available, {"unet", "v1.0"}, None, None) == ["v0.0", "v1.0-b", "v1.0-a"]
    assert pending(available, set(), "v1.0,v0.0", "v0.0") == ["v1.0"]
    with pytest.raises(SystemExit, match="nothing"):
        pending(available, set(), "nothing", None)
    found = stages(["v0.0", "v1.0-b"], "hub:x/y@v1", "abc", 6)
    assert [s.name for s in found] == ["ship-v0.0", "ship-v1.0-b"] and not any(s.required for s in found)
    assert found[0].env == {"HOT_DATASET": "hub:x/y@v1", "HOT_SCORER": "abc", "HOT_PROCS": "6"} and found[0].args == ("v0.0",)


def test_a_model_the_code_can_no_longer_build_is_not_in_the_catalogue() -> None:
    names = list(ship.catalogue(Files(["v0.0/decoder.pt", "v0.4.1-vit320-lite/decoder.pt"])))
    assert names == ["unet", "v0.0"] and "v0.4.1-vit320-lite" in ship.LEGACY


def test_the_first_two_models_name_their_dataset_by_the_old_tags() -> None:
    assert ship.LEGACY_TAGS == {"v0": "v0.0", "v1": "v0.1"}
