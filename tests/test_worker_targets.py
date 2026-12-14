from collections.abc import Sequence

import numpy as np
from hot_worker.preprocess import Label, pixel_polygons, tile_targets
from numpy.typing import NDArray
from worker_data import SIZE, TILE, label_box


def maps(labels: Sequence[Label] | None) -> NDArray[np.uint8]:
    return tile_targets(labels, TILE, SIZE, border_radius=2.0, interior_margin=1.0)


def test_no_labels_give_empty_maps_and_a_neutral_vector() -> None:
    result = maps(None)
    assert result.shape == (4, SIZE, SIZE) and result.dtype == np.uint8
    assert (result[:2] == 0).all()
    assert (result[2:] == round(0.5 * 255)).all()  # (v + 1) / 2 with v = 0


def test_interior_stays_off_the_outline_and_the_border_sits_on_it() -> None:
    result = maps([label_box(20, 20, 40, 40)])
    interior, border = result[0], result[1]
    assert interior[30, 30] == 255 and border[30, 30] == 0
    # the pixels next to the outline are half a pixel from it: 1 - 0.5 / border_radius of the tent
    assert border[30, 19] == border[30, 20] == round(0.75 * 255) and interior[30, 20] == 0
    assert border[30, 18] == border[30, 21] == round(0.25 * 255)  # 1.5 px away: the tent goes down on both sides
    assert border[30, 17] == border[30, 22] == 0 and interior[30, 10] == 0  # and ends at the radius


def test_vectors_point_to_the_centre_of_the_building() -> None:
    result = maps([label_box(20, 20, 40, 40)]).astype(np.float32) / 255 * 2 - 1
    vx, vy = result[2], result[3]
    assert vx[30, 22] > 0.9 and abs(vy[30, 22]) < 0.2  # left of the centre: points right
    assert vx[30, 38] < -0.9  # right of the centre: points left
    assert vy[22, 30] > 0.9  # above the centre (y is down): points down
    assert vy[38, 30] < -0.9


def test_a_building_cut_by_the_tile_border_has_no_outline_on_the_cut() -> None:
    result = maps([label_box(40, 20, 64, 40)])  # ends at the right border of the tile
    border = result[1]
    assert border[30, 39] == border[30, 40] == round(0.75 * 255)  # a real edge
    assert border[30, SIZE - 1] == 0  # the cut is no building edge


def test_two_buildings_each_get_their_own_vectors() -> None:
    result = maps([label_box(4, 20, 24, 40), label_box(40, 20, 60, 40)]).astype(np.float32) / 255 * 2 - 1
    assert result[2][30, 6] > 0.9 and result[2][30, 22] < -0.9  # towards the centre of the left building
    assert result[2][30, 42] > 0.9 and result[2][30, 58] < -0.9  # and of the right one


def test_pixel_polygons_are_in_pixels_with_holes_filled() -> None:
    ring = label_box(10, 10, 30, 30)
    (polygon,) = pixel_polygons([ring], TILE, SIZE)
    assert abs(polygon.area - 400) < 1e-3
    assert np.allclose(polygon.bounds, (10, 10, 30, 30), atol=1e-3)
    assert pixel_polygons(None, TILE, SIZE) == []
