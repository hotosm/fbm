from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.ignore import Area, read_ignore, write_ignore
from pipeline.steps.audit.common import Issue
from pipeline.steps.audit.weights import (
    FLOOR,
    LIFT,
    MIN_RAW,
    TILE_CAP,
    Piece,
    capped,
    channel_weights,
    pieces,
    taken,
    tile_areas,
)

KEY = (1, 2, 3)


def issue(kind: str, raw: float, p: float, area: BaseGeometry | None = None) -> Issue:
    return Issue(kind, KEY, box(10, 10, 60, 60) if area is None else area, p, {"raw": raw})


def test_a_pixel_weighs_one_minus_p_plus_p_over_the_lift() -> None:
    interior, border, vector = channel_weights("ghost", 0.9)
    assert interior == pytest.approx(0.1 + 0.9 / LIFT["ghost"][0])
    assert (border, vector) == (1.0, 1.0)  # a lift of 1 or less: the loss there is not the label's fault
    assert channel_weights("ghost", 0.0) == (1.0, 1.0, 1.0)


def test_no_weight_goes_under_the_floor() -> None:
    assert min(channel_weights("ghost", 1.0)) == FLOOR  # 1 / 5.54 is under it
    assert channel_weights("shift", 1.0)[2] == pytest.approx(max(FLOOR, 1 / LIFT["shift"][2]))


def test_only_the_issues_the_audit_is_sure_of_count() -> None:
    found = pieces([issue("ghost", MIN_RAW - 0.01, 0.9), issue("ghost", MIN_RAW, 0.9)])
    assert len(found) == 1 and found[0].kind == "ghost"


def test_the_weights_of_a_tile_are_moved_towards_one_past_the_cap() -> None:
    whole = Piece(box(0, 0, 256, 256), "ghost", 1.0, (FLOOR, 1.0, 1.0))
    assert taken([whole]) == pytest.approx([1 - FLOOR, 0, 0])
    after = capped([whole, Piece(box(0, 0, 10, 10), "shift", 1.0, (1.0, 0.5, 1.0))])
    assert taken(after).max() == pytest.approx(TILE_CAP, abs=0.01) and all(a.weights[0] > FLOOR for a in after)
    small = [Piece(box(0, 0, 50, 50), "ghost", 1.0, (FLOOR, 1.0, 1.0))]
    assert capped(small) == small  # under the cap nothing changes


def test_the_areas_of_a_tile_are_polygons_in_lon_lat() -> None:
    (area,) = tile_areas(KEY, [issue("ghost", 0.8, 0.9)])
    west, south, east, north = shapely.from_wkb(area.geometry).bounds
    assert area.kind == "ghost" and area.weights == channel_weights("ghost", 0.9)
    assert -180 < west < east < 180 and -90 < south < north < 90 and east - west < 0.01  # the part of one z19 tile


def test_a_file_keeps_the_areas_and_names_its_kinds_and_channels(tmp_path: Path) -> None:
    path = tmp_path / "ignore.parquet"
    wkb = shapely.to_wkb(box(0, 0, 1, 1))
    areas = {KEY: [Area(wkb, "shift", 0.8, (0.25, 0.6, 1.0))], (1, 2, 4): []}
    assert write_ignore(path, areas, ["ghost", "shift"]) == 1  # the tile with no area is left out
    meta = pq.read_schema(path).metadata or {}
    assert meta[b"format"] == b"2" and meta[b"kinds"] == b'["ghost", "shift"]' and meta[b"channels"] == b'["interior", "border", "vector"]'
    (read,) = read_ignore(path)[KEY]
    assert read.geometry == wkb and read.kind == "shift" and read.p == pytest.approx(0.8, abs=1 / 255)
    assert np.allclose(read.weights, (0.25, 0.6, 1.0), atol=1 / 255)
