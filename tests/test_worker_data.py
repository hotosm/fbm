import json
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, Unpack

import cv2
import numpy as np
import pytest
import torch
from hot_worker import recipe
from hot_worker.config import Config
from hot_worker.data import (
    SHARP,
    STORE,
    Tiles,
    WindowedTiles,
    load_split,
    load_windowed,
    make_loader,
    surround_weights,
    upsample,
)
from hot_worker.preprocess import decode_image
from hot_worker.windows import Window, tile_window
from worker_data import (
    SIZE,
    TILE,
    clipped_labels,
    jpeg,
    label_box,
    solid,
    write_split,
    write_tiles,
)


class PlainWindow(TypedDict):
    """The settings of the window that make it the tile."""

    shift: float
    min_side: float
    max_side: float
    max_angle: float
    mirror: float


class ConfigChanges(TypedDict, total=False):
    """The settings of Config that the tests change."""

    batch_size: int
    limit: int
    context: str | None
    shift: float
    min_side: float
    max_side: float
    max_angle: float
    mirror: float


def make_config(tmp_path: Path, **changes: Unpack[ConfigChanges]) -> Config:
    settings = Config(
        dataset=str(tmp_path / "data"),
        work=tmp_path / "work",
        out=tmp_path / "out",
        img_size=SIZE,
        batch_size=3,
        procs=2,
        device="cpu",
        context=None,
    )
    return replace(settings, **changes)


def test_an_image_is_decoded_to_the_stored_size() -> None:
    assert decode_image(jpeg(0), STORE).shape == (STORE, STORE, 3)
    small = cv2.imencode(".png", np.zeros((100, 100, 3), np.uint8))[1].tobytes()
    assert decode_image(small, STORE).shape == (STORE, STORE, 3)
    with pytest.raises(ValueError, match="decoded"):
        decode_image(b"not an image", STORE)


def test_images_are_scaled_up_to_floats_in_channels_first() -> None:
    images = torch.full((2, STORE, STORE, 3), 255, dtype=torch.uint8)
    x = upsample(images, 64)
    assert x.shape == (2, 3, 64, 64) and x.dtype == torch.float32 and x.max() == 1.0
    assert upsample(images, STORE).shape == (2, 3, STORE, STORE)


def test_a_split_gives_images_and_targets_and_their_labels(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=5)
    tiles = load_split(make_config(tmp_path), "train")
    assert isinstance(tiles, Tiles) and len(tiles) == 5
    image, targets = tiles[2]
    assert image.shape == (STORE, STORE, 3) and image.dtype == torch.uint8
    assert targets.shape == (3, SIZE, SIZE) and targets.dtype == torch.uint8 and targets[0].max() == 255
    labels = tiles.labels_of(1, 2)
    assert [xy for _, xy in labels] == [(300001, 200000), (300002, 200000)] and all(len(buildings) == 2 for buildings, _ in labels)


def test_a_dataset_in_another_layout_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "tiles"
    folder.mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"tile_x": [1], "tile_y": [2]}), folder / "train-00000.parquet")
    with pytest.raises(ValueError, match="pipeline.layout"):
        load_split(make_config(tmp_path), "train")


def test_the_loader_drops_the_ragged_tail_only_when_shuffling(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=5)
    cfg = make_config(tmp_path)
    tiles = load_split(cfg, "train")
    assert [len(images) for images, _ in make_loader(tiles, cfg, shuffle=True)] == [3]
    assert [len(images) for images, _ in make_loader(tiles, cfg, shuffle=False)] == [3, 2]


def test_the_same_seed_shuffles_the_same_way(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=6)
    cfg = make_config(tmp_path, batch_size=2)
    tiles = load_split(cfg, "train")

    def first_images(seed: int) -> torch.Tensor:
        return torch.cat([images.flatten(1)[:, :8] for images, _ in make_loader(tiles, cfg, shuffle=True, seed=seed)])

    assert torch.equal(first_images(1), first_images(1)) and not torch.equal(first_images(1), first_images(2))


PLAIN: PlainWindow = {"shift": 0.0, "min_side": 1.0, "max_side": 1.0, "max_angle": 0.0, "mirror": 0.0}  # the window is the tile


def test_the_window_that_is_the_tile_gives_the_targets_of_the_tile(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=3)
    cfg = make_config(tmp_path, **PLAIN)
    windowed, plain = load_windowed(cfg, "train"), load_split(cfg, "train")
    sample = windowed.sample(1, np.random.default_rng(0))
    expected = plain[1][1].numpy().astype(int)
    assert sample.image.shape == (SIZE, SIZE, 3) and sample.targets.shape == (3, SIZE, SIZE) and (sample.valid == 1).all()
    different = np.abs(sample.targets.astype(int) - expected)
    assert different.max() <= 12 and (different > 0).mean() < 0.01  # the same maps, up to the rounding of the map projection


def test_a_batch_of_windows_has_an_image_targets_a_mask_and_weights(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=6)
    cfg = make_config(tmp_path, batch_size=2)
    images, targets, valid, weights = next(iter(make_loader(load_windowed(cfg, "train"), cfg, shuffle=True)))
    assert images.shape == (2, SIZE, SIZE, 3) and images.dtype == torch.uint8
    assert targets.shape == (2, 3, SIZE, SIZE) and valid.shape == (2, 2, SIZE, SIZE) and weights.shape == (2, 2)


def test_a_building_cut_by_the_border_of_two_tiles_is_whole_in_a_window_over_both(tmp_path: Path) -> None:
    x, y = TILE
    pieces = clipped_labels(40, 20, 90, 44, anchor=(x, y), tiles=[(x, y), (x + 1, y)])  # 24 px of it in the first tile, 26 in the second
    colors = {(x, y): solid((200, 0, 0)), (x + 1, y): solid((0, 200, 0))}
    write_tiles(tmp_path / "data", "train", [(1, tx, ty, colors[(tx, ty)], [pieces[(tx, ty)]]) for tx, ty in colors])
    cfg = make_config(tmp_path)
    tiles = load_windowed(cfg, "train")
    sample = tiles.render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False)  # over the seam: pixel column 32 is the border of the tiles
    interior = sample.targets[0]
    assert (sample.valid == 1).all()
    assert (interior[32, 12:54] == 255).all()  # one building across the seam, not two: no outline (and so no margin) on the seam
    assert interior[32, 4] == 0 and interior[32, 61] == 0  # but it ends at its real ends (8 and 58 px)
    assert sample.image[10, 4, 0] > 150 and sample.image[10, 60, 1] > 150  # red on the left, green on the right


def test_a_tile_of_another_split_is_not_looked_at(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x, y, solid((200, 0, 0)), [label_box(4, 4, 28, 28, (x, y))])])
    write_tiles(tmp_path / "data", "validation", [(1, x + 1, y, solid((0, 200, 0)), [label_box(4, 4, 28, 28, (x + 1, y))])])
    tiles = load_windowed(make_config(tmp_path), "train")
    sample = tiles.render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False)  # half of it is over the validation tile
    assert abs(sample.valid.mean() - 0.5) < 0.02 and sample.image[:, SIZE // 2 :].max() == 0


def test_a_tile_of_another_project_is_not_looked_at(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(
        tmp_path / "data",
        "train",
        [(1, x, y, solid((200, 0, 0)), []), (2, x + 1, y, solid((0, 200, 0)), [])],
    )
    sample = load_windowed(make_config(tmp_path), "train").render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False)
    assert abs(sample.valid.mean() - 0.5) < 0.02


def test_the_sharp_images_come_from_the_context_where_it_has_them(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x, y, solid((200, 0, 0)), []), (1, x + 1, y, solid((200, 0, 0)), [])])
    write_tiles(tmp_path / "context", "train", [(1, x, y, solid((0, 200, 0), SHARP), [])])  # only the first tile is in the context
    cfg = make_config(tmp_path, context=str(tmp_path / "context"))
    tiles = load_windowed(cfg, "train")
    window = Window(x + 1.0, y + 0.5, 1.0)
    sharp, plain = tiles.render(1, window, sharp=True), tiles.render(1, window, sharp=False)
    assert sharp.image[10, 4, 1] > 150 and sharp.image[10, 4, 0] < 60  # green from the context on the left
    assert sharp.image[10, 60, 0] > 150  # and the stored red where the context has nothing
    assert plain.image[10, 4, 0] > 150 and plain.image[10, 4, 1] < 60  # the stored image when it is not asked for


def test_a_sample_takes_the_weights_of_its_project(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=2, project_id=7)
    manifest = tmp_path / "data" / "manifest.json"
    manifest.write_text(json.dumps({"projects": {"7": {"name": "n", "weight": 0.25}}}))
    sample = load_windowed(make_config(tmp_path), "train").sample(0, np.random.default_rng(0))
    assert np.allclose(sample.weights, [0.25, 0.25])
    manifest.write_text(json.dumps({"projects": {"7": {"name": "n", "weight": 1.0}}}))
    neutral = load_windowed(make_config(tmp_path), "train").sample(0, np.random.default_rng(0))
    assert np.allclose(neutral.weights, [1, 1])
    manifest.write_text(json.dumps({"projects": {"7": {"name": "n"}}}))  # a version before v1.0: no weights, and it says so
    with pytest.warns(UserWarning, match="no project weights"):
        old = load_windowed(make_config(tmp_path), "train").sample(0, np.random.default_rng(0))
    assert np.allclose(old.weights, [1, 1])


def test_the_same_generator_gives_the_same_sample_and_another_a_different_one(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=5)
    tiles = load_windowed(make_config(tmp_path), "train")
    first, again, other = (tiles.sample(2, np.random.default_rng(seed)) for seed in (1, 1, 2))
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(first.targets, other.targets)


def test_each_process_has_its_own_generator(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=2)
    tiles = load_windowed(make_config(tmp_path), "train")
    assert isinstance(tiles, WindowedTiles) and tiles.rng() is tiles.rng()


def test_without_any_sharp_image_under_the_window_the_stored_images_are_used_as_they_are(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x, y, solid((200, 0, 0)), [])])
    write_tiles(tmp_path / "context", "train", [(2, x, y, solid((0, 200, 0), SHARP), [])])  # another project's tile
    tiles = load_windowed(make_config(tmp_path, context=str(tmp_path / "context")), "train")
    window = tile_window((x, y))
    assert np.array_equal(tiles.render(1, window, sharp=True).image, tiles.render(1, window, sharp=False).image)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("degrees", [0, 37, 90, 180, -120])
def test_the_vectors_point_to_the_building_in_a_window_that_is_turned_or_mirrored(tmp_path: Path, degrees: int, mirror: bool) -> None:
    import math

    x, y = TILE
    write_tiles(
        tmp_path / "data", "train", [(1, x, y, solid((50, 50, 50)), [label_box(14, 14, 50, 50, (x, y))])]
    )  # a square at the middle of the tile
    sample = load_windowed(make_config(tmp_path), "train").render(
        1, Window(x + 0.5, y + 0.5, 1.0, math.radians(degrees), mirror), sharp=False
    )
    vectors = sample.targets[1:3].astype(np.float32) / 255 * 2 - 1
    centre = SIZE / 2
    for dx, dy in [(-12, 0), (12, 0), (0, -12), (0, 12), (-9, -9), (9, 9)]:
        pixel = (int(centre + dy), int(centre + dx))
        wanted = np.array([-dx, -dy]) / math.hypot(dx, dy)
        assert vectors[:, pixel[0], pixel[1]] @ wanted > 0.9, (degrees, mirror, dx, dy)


def test_several_context_folders_are_one_context(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x + i, y, solid((200, 0, 0)), []) for i in range(2)])
    write_tiles(tmp_path / "first", "train", [(1, x, y, solid((0, 200, 0), SHARP), [])])
    write_tiles(tmp_path / "second", "train", [(1, x + 1, y, solid((0, 200, 0), SHARP), [])])
    tiles = load_windowed(make_config(tmp_path, context=f"{tmp_path / 'first'},{tmp_path / 'second'}"), "train")
    assert tiles.context is not None and set(tiles.context.rows) == {(1, x, y), (1, x + 1, y)}


def test_only_the_train_split_is_loaded_for_training(tmp_path: Path) -> None:
    """The training, its validation pass and both watershed sweeps work on these tiles: the held-out splits must never get in."""
    for split in ("validation", "test"):
        with pytest.raises(ValueError, match="only the 'train' split"):
            load_windowed(make_config(tmp_path), split)


def test_a_tile_comes_with_the_map_around_it_that_its_split_has(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipe, "SURROUND", 32)
    write_split(tmp_path / "data", "validation", tiles=3)  # three tiles in a row
    tiles = load_split(replace(make_config(tmp_path), img_size=STORE), "validation")
    own = [decode_image(jpeg(i), STORE) for i in range(3)]
    middle, _ = tiles[1]
    assert middle.shape == (STORE + 64, STORE + 64, 3)
    picture = middle.numpy()
    assert np.array_equal(picture[32:-32, 32:-32], own[1])
    assert np.array_equal(picture[32:-32, :32], own[0][:, -32:]) and np.array_equal(picture[32:-32, -32:], own[2][:, :32])  # the last columns of the left tile, the first of the right
    assert not picture[:32].any() and not picture[-32:].any()  # no tile above or below
    assert not tiles[0][0].numpy()[:, :32].any()  # none to the left of the first


def test_the_surroundings_of_a_window_are_the_map_around_it_with_its_targets_and_its_middle_is_the_window_without_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_split(tmp_path / "data", "train", tiles=3)
    windowed = load_windowed(make_config(tmp_path), "train")
    window = Window(TILE[0] + 1.4, TILE[1] + 0.55, 1.2, angle=0.5, mirror=True)  # turned, mirrored and zoomed out: the map around it is turned with it
    alone = windowed.render(1, window, sharp=False)
    monkeypatch.setattr(recipe, "SURROUND", SIZE // 2)
    around = windowed.render(1, window, sharp=False)
    assert around.image.shape == (2 * SIZE, 2 * SIZE, 3) and alone.image.shape == (SIZE, SIZE, 3)
    assert around.targets.shape == (3, 2 * SIZE, 2 * SIZE) and around.valid.shape == (2, 2 * SIZE, 2 * SIZE)  # the targets and the loss cover the surroundings too
    middle = slice(SIZE // 2 + 4, SIZE // 2 + SIZE - 4)  # inside the window, away from its edge (where the labels of an outline are cut)
    assert np.abs(around.image[middle, middle].astype(int) - alone.image[4:-4, 4:-4].astype(int)).max() <= 1  # the same pixels, up to the rounding of the interpolation
    assert np.array_equal(around.targets[0, middle, middle], alone.targets[0, 4:-4, 4:-4])
    assert around.valid.sum() > alone.valid.sum()  # and the surroundings count where there are tiles


def test_the_loss_on_the_surroundings_falls_linearly_from_the_tile_to_the_edge() -> None:
    weights = surround_weights(96, 32, 0.3)
    assert weights.shape == (96, 96)
    assert (weights[32:64, 32:64] == 1).all()  # the tile
    assert weights[0, 48] == pytest.approx(0.3) and weights[48, 95] == pytest.approx(0.3) and weights[0, 0] == pytest.approx(0.3)  # the edge, the corners too
    assert weights[31, 48] == pytest.approx(1 - 0.7 / 32)  # one px past the tile
    assert (np.diff(weights[48, :32]) > 0).all() and (np.diff(weights[48, 64:]) < 0).all()  # falling outwards
    assert (surround_weights(64, 0, 0.3) == 1).all()  # no surroundings: all of it is the tile
