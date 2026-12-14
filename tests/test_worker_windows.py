import math

import numpy as np
import pytest
import shapely
from hot_worker.preprocess import (
    Label,
    cut_segments,
    geometry_to_pixels,
    join_pieces,
    label_geometries,
    lonlat_to_map,
    render_image,
    seen_pixels,
    tile_lat,
    tile_lon,
)
from hot_worker.windows import (
    MIN_VALID,
    Ranges,
    Window,
    draw_window,
    tile_window,
)
from shapely.geometry import Polygon, box

SIZE = 64
RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


def solid(color: tuple[int, int, int], size: int = 16) -> np.ndarray:
    image = np.empty((size, size, 3), np.uint8)
    image[:] = color
    return image


def test_the_window_that_is_the_tile_maps_pixels_to_the_tile() -> None:
    linear, offset = tile_window((10, 20)).to_map(SIZE)
    assert np.allclose(linear @ [0, 0] + offset, [10, 20]) and np.allclose(linear @ [SIZE, SIZE] + offset, [11, 21])
    assert np.allclose(linear @ [SIZE / 2, SIZE / 2] + offset, [10.5, 20.5])  # the middle of the image is the middle of the tile


def test_a_window_turned_a_quarter_keeps_its_middle_and_swaps_its_axes() -> None:
    window = Window(10.5, 20.5, 1.0, math.pi / 2)
    linear, offset = window.to_map(SIZE)
    assert np.allclose(linear @ [SIZE / 2, SIZE / 2] + offset, [10.5, 20.5])
    assert np.allclose(linear @ [SIZE, 0] + offset, [11, 20], atol=1e-9) or np.allclose(linear @ [SIZE, 0] + offset, [11, 21], atol=1e-9)


def test_the_tiles_of_a_window_are_those_it_overlaps() -> None:
    assert tile_window((10, 20)).tiles() == [(10, 20)]  # a window that only touches its neighbours does not see them
    assert sorted(Window(10.75, 20.5, 1.0).tiles()) == [(10, 20), (11, 20)]
    assert len(Window(10.5, 20.5, 1.5).tiles()) == 9 and len(Window(10.0, 20.0, 1.5).tiles()) == 4
    assert len(Window(10.5, 20.5, 1.0, math.radians(45)).tiles()) == 9  # the corners of a turned window reach the diagonal tiles


def test_a_drawn_window_stays_within_the_ranges_and_the_reach() -> None:
    ranges = Ranges(shift=0.25, min_side=0.84, max_side=1.5, max_angle=30)
    rng = np.random.default_rng(0)
    for _ in range(500):
        window = ranges.draw(rng, (100, 200))
        assert 0.84 <= window.side <= 1.5 and abs(math.degrees(window.angle)) <= 30
        assert abs(window.cx - 100.5) <= 0.25 and abs(window.cy - 200.5) <= 0.25
        assert all(abs(x - 100) <= ranges.reach and abs(y - 200) <= ranges.reach for x, y in window.tiles())


def test_the_sides_are_drawn_evenly_in_their_logarithm() -> None:
    rng = np.random.default_rng(0)
    sides = np.array([Ranges(min_side=0.5, max_side=2.0).draw(rng, (0, 0)).side for _ in range(4000)])
    assert abs(np.mean(sides < 1) - 0.5) < 0.04  # as often zoomed in as out


def test_the_ranges_of_the_identity_give_the_tile() -> None:
    ranges = Ranges(shift=0, min_side=1, max_side=1, max_angle=0, mirror=0)
    assert ranges.is_identity and draw_window(np.random.default_rng(0), ranges, (5, 6), {(5, 6)}, SIZE) == tile_window((5, 6))
    assert not Ranges().is_identity and not Ranges(shift=0, min_side=1, max_side=1, max_angle=0, mirror=0.5).is_identity


def test_lon_lat_and_the_map_agree_at_the_corners_of_tiles() -> None:
    corners = np.array([[tile_lon(300000), tile_lat(200000)], [tile_lon(300001), tile_lat(200001)]])
    assert np.allclose(lonlat_to_map(corners), [[300000, 200000], [300001, 200001]], atol=1e-6)


def test_a_geometry_is_moved_into_the_pixels_of_the_window() -> None:
    tile = box(tile_lon(10), tile_lat(21), tile_lon(11), tile_lat(20))  # the tile (10, 20) in lon/lat
    pixels = geometry_to_pixels(tile, tile_window((10, 20)), SIZE)
    assert np.allclose(pixels.bounds, (0, 0, SIZE, SIZE), atol=1e-6)
    shifted = geometry_to_pixels(
        tile, Window(10.75, 20.5, 1.0), SIZE
    )  # the window is 1/4 tile to the right: the tile moves 1/4 of the image left
    assert np.allclose(shifted.bounds, (-SIZE / 4, 0, 3 * SIZE / 4, SIZE), atol=1e-6)


def test_a_polygon_with_many_vertices_keeps_its_rings_closed() -> None:
    angles = np.linspace(0, 2 * math.pi, 1000, endpoint=False)
    circle = Polygon(np.stack([tile_lon(300000.5) + 1e-5 * np.cos(angles), tile_lat(200000.5) + 1e-5 * np.sin(angles)], 1))
    assert geometry_to_pixels(circle, Window(300000.6, 200000.4, 1.2, 0.3), SIZE).is_valid


def test_the_image_shows_the_tiles_where_they_are() -> None:
    images = {(0, 0): solid(RED), (1, 0): solid(GREEN)}
    image = render_image(Window(1.0, 0.5, 1.0), images, SIZE, 16)  # centred on the border between the two
    assert tuple(image[SIZE // 2, 2]) == RED and tuple(image[SIZE // 2, SIZE - 3]) == GREEN
    assert abs(int((image[SIZE // 2, :, 0] > 128).sum()) - SIZE // 2) <= 1


def test_where_there_is_no_tile_the_image_is_black_and_not_seen() -> None:
    images = {(0, 0): solid(RED)}
    window = Window(1.0, 0.5, 1.0)
    image = render_image(window, images, SIZE, 16)
    seen = seen_pixels(window, {(0, 0)}, SIZE)
    assert tuple(image[SIZE // 2, SIZE - 3]) == (0, 0, 0) and not seen[SIZE // 2, SIZE - 3] and seen[SIZE // 2, 2]
    assert abs(seen.mean() - 0.5) < 0.02


def test_a_turned_window_turns_the_picture() -> None:
    images = {(0, 0): np.concatenate([solid(RED, 16)[:, :8], solid(BLUE, 16)[:, 8:]], 1)}  # left half red, right half blue
    quarter = render_image(Window(0.5, 0.5, 1.0, math.pi / 2), images, SIZE, 16)
    assert (
        tuple(quarter[2, SIZE // 2]) == BLUE and tuple(quarter[SIZE - 3, SIZE // 2]) == RED
    )  # the window's axes turned clockwise on the map, so the picture is turned the other way: blue on top
    eighth = render_image(Window(0.5, 0.5, 0.5, math.radians(10)), images, SIZE, 16)
    assert (eighth[SIZE // 2] != 0).any()  # a turn by any angle is sampled, not rejected


def test_a_sharper_tile_gives_a_sharper_picture() -> None:
    sharp = np.zeros((32, 32, 3), np.uint8)
    sharp[::2] = 255  # lines one pixel wide
    image = render_image(tile_window((0, 0)), {(0, 0): sharp}, 32, 32)
    assert np.array_equal(image, sharp)  # one pixel of the picture for each pixel of the tile


def test_a_window_is_drawn_again_until_it_sees_enough() -> None:
    ranges = Ranges(shift=0.25, min_side=1.0, max_side=1.5, max_angle=0, mirror=0)
    rng = np.random.default_rng(1)
    for _ in range(100):
        window = draw_window(rng, ranges, (0, 0), {(0, 0)}, SIZE)  # a lone tile: most large windows see too little
        assert seen_pixels(window, {(0, 0)}, SIZE).mean() >= MIN_VALID or window == tile_window((0, 0))


def test_the_pieces_of_a_building_that_the_tile_borders_cut_are_put_together() -> None:
    whole = box(0, 0, 2, 1)
    left, right = shapely.intersection(whole, box(0, 0, 1, 1)), shapely.intersection(whole, box(1, 0, 2, 1))
    other = box(5, 5, 6, 6)
    joined = join_pieces([(1, left), (2, other), (1, right)])
    assert (
        len(joined) == 2
        and any(abs(g.area - 2) < 1e-9 and g.geom_type == "Polygon" for g in joined)
        and any(g.equals(other) for g in joined)
    )


def test_the_edge_of_what_a_window_sees_lies_between_tiles_that_are_there_and_not() -> None:
    window = Window(1.0, 0.5, 1.0)  # half over tile (0, 0), half over (1, 0)
    both = cut_segments(window, {(0, 0), (1, 0)}, SIZE)
    one = cut_segments(window, {(0, 0)}, SIZE)
    image_edge = [[0, 0, SIZE, 0], [SIZE, 0, SIZE, SIZE], [SIZE, SIZE, 0, SIZE], [0, SIZE, 0, 0]]
    assert np.array_equal(both[:4], image_edge) and np.array_equal(one[:4], image_edge)
    seam = [s for s in one[4:] if np.allclose(s[[0, 2]], SIZE / 2)]  # the side between the tile that is there and the one that is not
    assert len(seam) == 1 and sorted(seam[0][[1, 3]]) == pytest.approx([0, SIZE])
    assert not any(np.allclose(s[[0, 2]], SIZE / 2) for s in both[4:])  # no seam between two tiles that are both there
    assert len(both) == 4 + 6 and len(one) == 4 + 4  # the outline of two tiles side by side, and of one


def test_only_a_real_osm_id_joins_pieces_across_tiles() -> None:
    piece = shapely.to_wkb(box(0, 0, 1, 1))
    labels: list[Label] = [
        {"osm_id": 5, "geometry": piece},
        {"osm_id": 0, "geometry": piece},
        {"osm_id": -1, "geometry": piece},
        {"osm_id": None, "geometry": piece},
        {"geometry": piece},
    ]
    here, next_door = [i for i, _ in label_geometries(labels, (3, 4))], [i for i, _ in label_geometries(labels, (4, 4))]
    assert here[0] == next_door[0] == 5  # an OSM building has one identity on every tile
    assert len(set(here[1:] + next_door[1:])) == 8 and not set(here[1:]) & set(next_door[1:])  # the others are of their tile alone
    assert label_geometries(None, (3, 4)) == []


def test_a_mirrored_window_shows_the_map_left_to_right_reversed() -> None:
    images = {(0, 0): np.concatenate([solid(RED, 16)[:, :8], solid(BLUE, 16)[:, 8:]], 1)}  # left half red, right half blue
    plain = render_image(tile_window((0, 0)), images, SIZE, 16)
    mirrored = render_image(Window(0.5, 0.5, 1.0, mirror=True), images, SIZE, 16)
    assert tuple(plain[SIZE // 2, 2]) == RED and tuple(mirrored[SIZE // 2, 2]) == BLUE and tuple(mirrored[SIZE // 2, SIZE - 3]) == RED
    assert np.array_equal(mirrored, plain[:, ::-1])  # exactly, for a window that is the tile


def test_a_window_can_turn_all_the_way_round_and_mirror_and_still_reach_only_its_neighbours() -> None:
    ranges = Ranges(shift=0.25, min_side=0.84, max_side=1.5, max_angle=180, mirror=0.5)
    rng = np.random.default_rng(0)
    windows = [ranges.draw(rng, (100, 200)) for _ in range(2000)]
    assert max(abs(math.degrees(w.angle)) for w in windows) > 170 and abs(np.mean([w.mirror for w in windows]) - 0.5) < 0.05
    assert all(abs(x - 100) <= ranges.reach and abs(y - 200) <= ranges.reach for w in windows for x, y in w.tiles())
    assert ranges.reach == 2 and Ranges(max_angle=0, mirror=0).reach == 1 and Ranges(max_side=1.0, shift=0, max_angle=0).reach == 1


def test_a_mirror_does_not_change_which_tiles_a_window_sees() -> None:
    assert sorted(Window(10.6, 20.4, 1.2, 0.5).tiles()) == sorted(Window(10.6, 20.4, 1.2, 0.5, mirror=True).tiles())
