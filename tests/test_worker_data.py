import json
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, Unpack

import cv2
import numpy as np
import pytest
import torch
from hot_worker.config import Config
from hot_worker.data import (
    SHARP,
    STORE,
    Tiles,
    WindowedTiles,
    load_split,
    load_windowed,
    make_loader,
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
    ignore: bool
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
        ignore=False,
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
    assert targets.shape == (4, SIZE, SIZE) and targets.dtype == torch.uint8 and targets[0].max() == 255
    labels = tiles.labels_of(1, 2)
    assert [xy for _, xy in labels] == [(300001, 200000), (300002, 200000)] and all(len(buildings) == 2 for buildings, _ in labels)


def test_a_dataset_in_another_layout_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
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
    assert sample.image.shape == (SIZE, SIZE, 3) and sample.targets.shape == (4, SIZE, SIZE) and (sample.valid == 1).all()
    different = np.abs(sample.targets.astype(int) - expected)
    assert different.max() <= 12 and (different > 0).mean() < 0.01  # the same maps, up to the rounding of the map projection


def test_a_batch_of_windows_has_an_image_targets_a_mask_and_weights(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=6)
    cfg = make_config(tmp_path, batch_size=2)
    images, targets, valid, weights = next(iter(make_loader(load_windowed(cfg, "train"), cfg, shuffle=True)))
    assert images.shape == (2, SIZE, SIZE, 3) and images.dtype == torch.uint8
    assert targets.shape == (2, 4, SIZE, SIZE) and valid.shape == (2, 3, SIZE, SIZE) and weights.shape == (2, 3)


def test_a_building_cut_by_the_border_of_two_tiles_is_whole_in_a_window_over_both(tmp_path: Path) -> None:
    x, y = TILE
    pieces = clipped_labels(40, 20, 90, 44, anchor=(x, y), tiles=[(x, y), (x + 1, y)])  # 24 px of it in the first tile, 26 in the second
    colors = {(x, y): solid((200, 0, 0)), (x + 1, y): solid((0, 200, 0))}
    write_tiles(tmp_path / "data", "train", [(1, tx, ty, colors[(tx, ty)], [pieces[(tx, ty)]]) for tx, ty in colors])
    cfg = make_config(tmp_path)
    tiles = load_windowed(cfg, "train")
    sample = tiles.render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False)  # over the seam: pixel column 32 is the border of the tiles
    interior, border = sample.targets[0], sample.targets[1]
    assert (sample.valid == 1).all()
    assert (interior[32, 12:54] == 255).all()  # one building across the seam, not two
    assert border[32, 30:35].max() == 0  # and no outline on the seam
    assert border[32, 8] > 0 and border[32, 57] > 0  # but at its real ends (8 and 58 px)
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
    assert np.allclose(sample.weights, [0.25, 0.25, 0.25])
    manifest.write_text(json.dumps({"projects": {"7": {"name": "n", "weight": 1.0}}}))
    neutral = load_windowed(make_config(tmp_path), "train").sample(0, np.random.default_rng(0))
    assert np.allclose(neutral.weights, [1, 1, 1])
    manifest.write_text(json.dumps({"projects": {"7": {"name": "n"}}}))  # a version before v1.0: no weights, and it says so
    with pytest.warns(UserWarning, match="no project weights"):
        old = load_windowed(make_config(tmp_path), "train").sample(0, np.random.default_rng(0))
    assert np.allclose(old.weights, [1, 1, 1])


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
    vectors = sample.targets[2:4].astype(np.float32) / 255 * 2 - 1
    centre = SIZE / 2
    for dx, dy in [(-12, 0), (12, 0), (0, -12), (0, 12), (-9, -9), (9, 9)]:
        pixel = (int(centre + dy), int(centre + dx))
        wanted = np.array([-dx, -dy]) / math.hypot(dx, dy)
        assert vectors[:, pixel[0], pixel[1]] @ wanted > 0.9, (degrees, mirror, dx, dy)


def test_the_training_split_can_join_the_splits_and_a_window_then_sees_across_them(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x, y, solid((200, 0, 0)), [])])
    write_tiles(tmp_path / "data", "validation", [(1, x + 1, y, solid((0, 200, 0)), [])])
    write_tiles(tmp_path / "data", "test", [(1, x + 2, y, solid((0, 0, 200)), [])])
    tiles = load_windowed(make_config(tmp_path), "train+validation+test")
    assert len(tiles) == 3
    assert load_windowed(make_config(tmp_path), "train").render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False).valid.mean() < 0.6
    assert tiles.render(1, Window(x + 1.0, y + 0.5, 1.0), sharp=False).valid.min() == 1  # the next tile is of another split, and is there


def test_several_context_folders_are_one_context(tmp_path: Path) -> None:
    x, y = TILE
    write_tiles(tmp_path / "data", "train", [(1, x + i, y, solid((200, 0, 0)), []) for i in range(2)])
    write_tiles(tmp_path / "first", "train", [(1, x, y, solid((0, 200, 0), SHARP), [])])
    write_tiles(tmp_path / "second", "train", [(1, x + 1, y, solid((0, 200, 0), SHARP), [])])
    tiles = load_windowed(make_config(tmp_path, context=f"{tmp_path / 'first'},{tmp_path / 'second'}"), "train")
    assert tiles.context is not None and set(tiles.context.rows) == {(1, x, y), (1, x + 1, y)}


def write_ignore(path: Path, area: bytes, channels: list[str], weights: list[int]) -> None:
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    area_type = pa.struct([("geometry", pa.binary()), ("kind", pa.uint8()), ("p", pa.uint8()), ("weights", pa.list_(pa.uint8()))])
    row = {"geometry": area, "kind": 0, "p": 200, "weights": weights}
    table = pa.table(
        {
            "project_id": pa.array([1], pa.int32()),
            "tile_x": pa.array([TILE[0]], pa.int32()),
            "tile_y": pa.array([TILE[1]], pa.int32()),
            "areas": pa.array([[row]], pa.list_(area_type)),
        }
    ).replace_schema_metadata({"channels": json.dumps(channels)})
    pq.write_table(table, path)


def test_the_ignore_areas_weigh_each_loss_by_their_own_weight(tmp_path: Path) -> None:
    import shapely
    from worker_data import tile_polygon

    write_split(tmp_path / "data", "train", tiles=2)
    area = shapely.to_wkb(tile_polygon(36, 4, 60, 28, TILE))  # in the north-east of the first tile, where it has no building
    write_ignore(
        tmp_path / "data" / "ignore.parquet", area, ["vector", "interior"], [51, 128]
    )  # the border is not named: it counts in full
    with_ignore = load_windowed(make_config(tmp_path, ignore=True, **PLAIN), "train")
    sample = with_ignore.render(1, tile_window(TILE), sharp=False)
    assert sample.valid.shape == (3, SIZE, SIZE)
    assert np.allclose(sample.valid[:, 8:24, 40:56].reshape(3, -1).T, [128 / 255, 1, 51 / 255])  # interior, border, vector
    assert (sample.valid[1] == 1).all()
    assert np.allclose(sample.valid[0, 8:24, 61:62], np.sqrt(128 / 255), atol=1e-3)  # AREA_REACH is 2 px of this image: half-way there, the square root
    assert (sample.valid[0, 8:24, 36 - 4 : 36 - 3] == 1).all() and (sample.valid[0, 40:, :] == 1).all()  # and in full beyond it
    assert (with_ignore.render(1, tile_window((TILE[0] + 1, TILE[1])), sharp=False).valid == 1).all()  # the other tile has none
    assert (load_windowed(make_config(tmp_path, **PLAIN), "train").render(1, tile_window(TILE), sharp=False).valid == 1).all()


def test_the_first_format_of_the_ignore_file_counts_for_half_in_every_loss_with_a_hard_edge(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely
    from worker_data import tile_polygon

    write_split(tmp_path / "data", "train", tiles=2)
    area = shapely.to_wkb(tile_polygon(36, 4, 60, 28, TILE))
    table = pa.table(
        {
            "project_id": pa.array([1], pa.int32()),
            "tile_x": pa.array([TILE[0]], pa.int32()),
            "tile_y": pa.array([TILE[1]], pa.int32()),
            "ignore": pa.array([[area]], pa.list_(pa.binary())),
        }
    )
    pq.write_table(table, tmp_path / "data" / "ignore.parquet")
    sample = load_windowed(make_config(tmp_path, ignore=True, **PLAIN), "train").render(1, tile_window(TILE), sharp=False)
    assert np.allclose(sample.valid[:, 8:24, 40:56], 0.5)
    assert (sample.valid[:, 8:24, 61:62] == 1).all()  # and a hard edge: the pixel next to the area counts in full


def test_a_dataset_without_ignore_areas_has_none(tmp_path: Path) -> None:
    write_split(tmp_path / "data", "train", tiles=2)
    assert load_windowed(make_config(tmp_path, ignore=True, **PLAIN), "train").ignore is None


def test_the_reader_takes_the_file_the_pipeline_writes_and_skips_channels_it_does_not_know(tmp_path: Path) -> None:
    import shapely
    from worker_data import tile_polygon

    from pipeline.ignore import Area, write_ignore

    write_split(tmp_path / "data", "train", tiles=2)
    area = shapely.to_wkb(tile_polygon(36, 4, 60, 28, TILE))
    write_ignore(tmp_path / "data" / "ignore.parquet", {(1, *TILE): [Area(area, "ghost", 0.9, (0.25, 1.0, 0.5, 0.1))]}, ["ghost"], ["interior", "border", "vector", "colour"])
    sample = load_windowed(make_config(tmp_path, ignore=True, **PLAIN), "train").render(1, tile_window(TILE), sharp=False)
    assert np.allclose(sample.valid[:, 8:24, 40:56].reshape(3, -1).T, [0.25, 1.0, 0.5], atol=1 / 255)  # the fourth channel is not a loss of this reader
