from collections.abc import Sequence

import numpy as np
from hot_worker.preprocess import Label, building_centre, pixel_polygons, tile_targets
from numpy.typing import NDArray
from scipy import ndimage
from worker_data import SIZE, TILE, label_box


def maps(labels: Sequence[Label] | None) -> NDArray[np.uint8]:
    return tile_targets(labels, TILE, SIZE, interior_margin=1.0)


def test_no_labels_give_an_empty_interior_and_a_neutral_vector() -> None:
    result = maps(None)
    assert result.shape == (3, SIZE, SIZE) and result.dtype == np.uint8
    assert (result[0] == 0).all()
    assert (result[1:] == round(0.5 * 255)).all()  # (v + 1) / 2 with v = 0


def test_interior_stays_the_margin_inside_the_outline() -> None:
    interior = maps([label_box(20, 20, 40, 40)])[0]
    assert interior[30, 30] == 255
    assert interior[30, 20] == interior[30, 39] == 0  # half a pixel from the outline, inside: within the margin
    assert interior[30, 21] == interior[30, 38] == 255  # 1.5 px inside
    assert interior[30, 19] == interior[30, 10] == 0  # outside


def test_vectors_point_to_the_centre_of_the_building() -> None:
    result = maps([label_box(20, 20, 40, 40)]).astype(np.float32) / 255 * 2 - 1
    vx, vy = result[1], result[2]
    assert vx[30, 22] > 0.9 and abs(vy[30, 22]) < 0.2  # left of the centre: points right
    assert vx[30, 38] < -0.9  # right of the centre: points left
    assert vy[22, 30] > 0.9  # above the centre (y is down): points down
    assert vy[38, 30] < -0.9


def test_a_building_cut_by_the_tile_border_has_no_outline_on_the_cut() -> None:
    interior = maps([label_box(40, 20, 64, 40)])[0]  # ends at the right border of the tile
    assert interior[30, 40] == 0 and interior[30, 41] == 255  # a real edge: the margin
    assert interior[30, SIZE - 1] == 255  # the cut is no building edge: the interior goes on to it


def test_two_buildings_each_get_their_own_vectors() -> None:
    result = maps([label_box(4, 20, 24, 40), label_box(40, 20, 60, 40)]).astype(np.float32) / 255 * 2 - 1
    assert result[1][30, 6] > 0.9 and result[1][30, 22] < -0.9  # towards the centre of the left building
    assert result[1][30, 42] > 0.9 and result[1][30, 58] < -0.9  # and of the right one


def test_pixel_polygons_are_in_pixels_with_holes_filled() -> None:
    ring = label_box(10, 10, 30, 30)
    (polygon,) = pixel_polygons([ring], TILE, SIZE)
    assert abs(polygon.area - 400) < 1e-3
    assert np.allclose(polygon.bounds, (10, 10, 30, 30), atol=1e-3)
    assert pixel_polygons(None, TILE, SIZE) == []


def test_the_vectors_of_a_long_building_point_at_its_middle_not_at_an_end_of_its_ridge() -> None:
    result = maps([label_box(10, 20, 50, 30)]).astype(np.float32) / 255 * 2 - 1  # 40 px wide, 10 px high: the deepest pixels are a ridge along it
    vx, vy = result[1], result[2]
    assert vx[25, 14] > 0.9 and abs(vy[25, 14]) < 0.2  # near the left end: along the building, towards the middle
    assert vx[25, 46] < -0.9 and abs(vy[25, 46]) < 0.2  # near the right end: the same from the other side
    assert vx[25, 27] > 0 > vx[25, 33]  # and the two sides meet at the middle (x = 30)


def test_the_centre_of_a_bent_building_is_a_pixel_of_it() -> None:
    mask = np.zeros((40, 40), bool)
    mask[5:35, 5:12] = mask[5:35, 28:35] = mask[28:35, 5:35] = True  # a U
    dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1].astype(np.float32)
    xs, ys = np.meshgrid(np.arange(40) + 0.5, np.arange(40) + 0.5)
    cx, cy = building_centre(xs, ys, mask, dist, float(dist.max()))
    assert mask[int(cy), int(cx)]
