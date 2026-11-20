import cv2
import numpy as np
import shapely

from finetune.match import FEATURES, features, matched_rows, recolour, spread_tiles, tile_colours
from training.hot_worker.preprocess import tile_lat, tile_lon

TILE = (300_000, 250_000)


def _square(fx: float, fy: float, side: float) -> bytes:
    """A square at (fx, fy) of the tile, `side` a share of the tile, as WKB in lon/lat."""
    x, y = TILE
    lon = [tile_lon(x + fx), tile_lon(x + fx + side)]
    lat = [tile_lat(y + fy), tile_lat(y + fy + side)]
    return shapely.to_wkb(shapely.box(lon[0], lat[1], lon[1], lat[0]))


def test_an_empty_tile_has_no_features() -> None:
    assert (features([], TILE) == 0).all()


def test_features_count_cover_and_rectangularity() -> None:
    one = features([_square(0.1, 0.1, 0.1)], TILE)
    two = features([_square(0.1, 0.1, 0.1), _square(0.5, 0.5, 0.1)], TILE)
    count, coverage, area, rectangular = (FEATURES.index(n) for n in ("log_count", "coverage", "log_area", "rectangularity"))
    assert two[count] > one[count] and abs(two[coverage] - 2 * one[coverage]) < 1e-3
    assert abs(two[area] - one[area]) < 1e-6 and abs(one[rectangular] - 1) < 1e-3
    assert abs(one[coverage] - 0.01) < 1e-3


def test_matching_follows_the_project_and_takes_each_tile_once() -> None:
    train = np.array([[0.0, 0], [0.1, 0], [5, 5], [5.1, 5], [9, 9]])
    rows = matched_rows(np.array([[0.0, 0]]), train, 2, seed=0)
    assert rows.tolist() == [0, 1]


def test_spread_tiles_start_in_the_middle_then_go_far() -> None:
    tiles = [(x, 0) for x in range(11)]
    assert spread_tiles(tiles, 3) == [5, 0, 10]


def test_recolour_moves_the_mean_and_leaves_unseen_pixels() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(60, 120, (32, 32, 3), dtype=np.uint8)
    seen = np.zeros((32, 32), np.bool_)
    seen[:, :16] = True
    reference = np.array([[180.0, 128, 128], [10, 3, 3]])
    out = recolour(image, seen, reference)
    assert (out[~seen] == image[~seen]).all()
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float64)[seen]
    assert abs(lab[:, 0].mean() - 180) < 3


def test_tile_colours_leave_out_white_padding() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(60, 120, (256, 256, 3), dtype=np.uint8)
    padded = image.copy()
    padded[:, 192:] = 255  # a quarter of the tile has no imagery, padded white
    assert np.allclose(tile_colours(padded), tile_colours(image[:, :192]), atol=0.5)
