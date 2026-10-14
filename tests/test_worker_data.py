import cv2
import numpy as np
import pytest
import torch
from hot_worker.config import Config
from hot_worker.data import (
    STORE,
    Tiles,
    decode_image,
    load_split,
    make_loader,
    upsample,
)
from worker_data import SIZE, jpeg, write_split


def make_config(tmp_path, **changes) -> Config:
    settings = {
        "dataset": str(tmp_path / "data"),
        "work": tmp_path / "work",
        "out": tmp_path / "out",
        "img_size": SIZE,
        "batch_size": 3,
        "procs": 2,
        "device": "cpu",
    }
    return Config(**{**settings, **changes})


def test_an_image_is_decoded_to_the_stored_size():
    assert decode_image(jpeg(0)).shape == (STORE, STORE, 3)
    small = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()
    assert decode_image(small).shape == (STORE, STORE, 3)
    with pytest.raises(ValueError, match="decoded"):
        decode_image(b"not an image")


def test_images_are_scaled_up_to_floats_in_channels_first():
    images = torch.full((2, STORE, STORE, 3), 255, dtype=torch.uint8)
    x = upsample(images, 64)
    assert x.shape == (2, 3, 64, 64) and x.dtype == torch.float32 and x.max() == 1.0
    assert upsample(images, STORE).shape == (2, 3, STORE, STORE)


def test_a_split_gives_images_and_targets_and_their_labels(tmp_path):
    write_split(tmp_path / "data", "train", tiles=5)
    tiles = load_split(make_config(tmp_path), "train")
    assert isinstance(tiles, Tiles) and len(tiles) == 5
    image, targets = tiles[2]
    assert image.shape == (STORE, STORE, 3) and image.dtype == torch.uint8
    assert targets.shape == (4, SIZE, SIZE) and targets.dtype == torch.uint8 and targets[0].max() == 255
    labels = tiles.labels_of(1, 2)
    assert [xy for _, xy in labels] == [(300001, 200000), (300002, 200000)] and all(len(buildings) == 2 for buildings, _ in labels)


def test_the_limit_keeps_the_first_tiles(tmp_path):
    write_split(tmp_path / "data", "train", tiles=5)
    assert len(load_split(make_config(tmp_path, limit=2), "train")) == 2


def test_a_dataset_in_another_layout_is_refused(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"tile_x": [1], "tile_y": [2]}), folder / "train-00000.parquet")
    with pytest.raises(ValueError, match="pipeline.layout"):
        load_split(make_config(tmp_path), "train")


def test_the_loader_drops_the_ragged_tail_only_when_shuffling(tmp_path):
    write_split(tmp_path / "data", "train", tiles=5)
    cfg = make_config(tmp_path)
    tiles = load_split(cfg, "train")
    assert [len(images) for images, _ in make_loader(tiles, cfg, shuffle=True)] == [3]
    assert [len(images) for images, _ in make_loader(tiles, cfg, shuffle=False)] == [3, 2]


def test_the_same_seed_shuffles_the_same_way(tmp_path):
    write_split(tmp_path / "data", "train", tiles=6)
    cfg = make_config(tmp_path, batch_size=2)
    tiles = load_split(cfg, "train")

    def first_images(seed: int) -> torch.Tensor:
        return torch.cat([images.flatten(1)[:, :8] for images, _ in make_loader(tiles, cfg, shuffle=True, seed=seed)])

    assert torch.equal(first_images(1), first_images(1)) and not torch.equal(first_images(1), first_images(2))
