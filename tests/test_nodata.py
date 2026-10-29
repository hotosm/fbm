import numpy as np
import pytest
from numpy.typing import NDArray
from shapely.geometry import box

from pipeline.base import Building, TileMeta
from pipeline.steps.nodata import MIN_PX, MIN_PX_WHITE, nodata, padding
from pipeline.tile import tile_bounds

X, Y = 361313, 199746
META = TileMeta(project_id=1, tile_x=X, tile_y=Y, width=256, height=256)
WEST, SOUTH, EAST, NORTH = tile_bounds(X, Y)


def image(fill: int = 120) -> NDArray[np.uint8]:
    return np.full((256, 256, 3), fill, np.uint8)


def building(osm_id: int, x0: float, y0: float, x1: float, y1: float) -> Building:
    """A rectangle given in fractions of the tile, (0, 0) the north-west corner."""
    w, h = EAST - WEST, NORTH - SOUTH
    return Building(osm_id, box(WEST + x0 * w, NORTH - y1 * h, WEST + x1 * w, NORTH - y0 * h))


@pytest.mark.parametrize("value", [0, 255])
def test_padding_along_the_border_is_found_in_black_and_in_white(value: int) -> None:
    tile = image()
    tile[:, 200:] = value  # the right quarter has no imagery
    found = padding(tile)
    assert found[:, 200:].all() and not found[:, :190].any()


@pytest.mark.parametrize("value", [0, 255])
def test_a_black_or_white_region_inside_the_imagery_is_not_padding(value: int) -> None:
    tile = image()
    tile[100:140, 100:140] = value  # a roof or a shadow: it does not touch the border
    assert not padding(tile).any()


@pytest.mark.parametrize("value", [0, 255])
def test_a_small_region_at_the_border_is_not_padding(value: int) -> None:
    tile = image()
    tile[0:4, 0:4] = value  # 16 pixels, under MIN_PX
    assert 16 < MIN_PX and not padding(tile).any()


def test_the_smeared_edge_of_the_padding_goes_with_it() -> None:
    tile = image()
    tile[:, 200:] = 255
    tile[:, 198:200] = 250  # JPEG smears the edge: not pure white, but at least 255 - RIM
    found = padding(tile)
    assert found[:, 198:].all() and not found[:, :196].any()
    dark = image()
    dark[:, 200:] = 0
    dark[:, 198:200] = 6
    assert padding(dark)[:, 198:].all()


def test_a_white_roof_at_the_border_is_only_padding_when_it_is_pure_white() -> None:
    tile = image()
    tile[:, 200:] = 240  # a bright roof, not no-data
    assert not padding(tile).any()


@pytest.mark.parametrize("value", [0, 255])
def test_labels_are_cut_off_the_padding_and_those_wholly_on_it_removed(value: int) -> None:
    tile = image()
    tile[:, 128:] = value  # the right half is padding
    inside, across, outside = building(1, 0.1, 0.1, 0.3, 0.3), building(2, 0.4, 0.4, 0.7, 0.6), building(3, 0.8, 0.1, 0.95, 0.3)
    result = nodata(tile, [inside, across, outside], META)
    assert [b.osm_id for b in result.buildings] == [1, 2]
    padding_share = result.info["padding"]
    assert isinstance(padding_share, float)
    assert result.info["cut"] == [2] and result.info["removed"] == [3] and abs(padding_share - 0.5) < 0.01
    assert result.confidence == pytest.approx(0.5, abs=0.01)
    cut = next(b for b in result.buildings if b.osm_id == 2)
    assert cut.geometry.bounds[2] < WEST + 0.52 * (EAST - WEST) and cut.geometry.area < across.geometry.area


def test_a_tile_without_padding_is_left_as_it_is() -> None:
    labels = [building(1, 0.1, 0.1, 0.3, 0.3)]
    result = nodata(image(), labels, META)
    assert result.buildings == labels and result.info["padding"] == 0 and result.confidence == 1.0


def test_a_white_region_at_the_border_has_to_be_large_to_be_padding_but_a_black_one_does_not() -> None:
    tile = image()
    tile[:30, :60] = 255  # 1,800 pixels: a white roof cut by the tile border, more than MIN_PX but under MIN_PX_WHITE
    assert MIN_PX < 1800 < MIN_PX_WHITE and not padding(tile).any()
    black = image()
    black[:30, :60] = 0
    assert padding(black)[:30, :60].all()
    tile[:60, :60] = 255  # 3,600 pixels
    assert padding(tile)[:60, :60].all()
