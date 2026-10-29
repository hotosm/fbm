from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from numpy.typing import NDArray
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, StepResult, TileMeta
from pipeline.final import run_final
from pipeline.layout import TileInput, build_table, to_pieces, write_part
from pipeline.predictions import PredictionSet
from pipeline.steps.missing import Missing
from pipeline.tile import tile_bounds, tile_id

X, Y = 361313, 199746
META = TileMeta(1, X, Y, 256, 256)
IMAGE = np.zeros((256, 256, 3), np.uint8)


def square(fx: tuple[float, float], fy: tuple[float, float], osm_id: int = 7) -> Building:
    """A building covering fractions fx, fy of tile (X, Y), in lon/lat."""
    west, south, east, north = tile_bounds(X, Y)
    w, h = east - west, north - south
    return Building(osm_id, box(west + fx[0] * w, north - fy[1] * h, west + fx[1] * w, north - fy[0] * h))


@pytest.fixture
def predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PredictionSet:
    """Two predicted buildings on tile (X, Y), one sure (0.9) and one not (0.3), and none on (X + 1, Y)."""
    from predictions.format import polygon_table

    sure, unsure = square((0.1, 0.3), (0.1, 0.3)).geometry, square((0.6, 0.8), (0.6, 0.8)).geometry
    keys = {"project_id": pa.array([1, 1], pa.int32()), "tile_id": pa.array([tile_id(X, Y), tile_id(X + 1, Y)]), "split": pa.array(["train", "train"])}
    instances = [[(1, shapely.to_wkb(sure), 0.9, False), (2, shapely.to_wkb(unsure), 0.3, False)], []]
    path = tmp_path / "polygons.parquet"
    pq.write_table(polygon_table(keys, np.array([[X, Y], [X + 1, Y]]), instances), path)

    def download(*args: object, **kwargs: object) -> str:
        return str(path)

    monkeypatch.setattr("pipeline.predictions.hf_hub_download", download)
    return PredictionSet("test")


def test_a_sure_building_without_a_label_is_ignored_with_a_margin(predictions: PredictionSet) -> None:
    result = Missing(predictions)(IMAGE, [], META)
    (area,) = result.ignore
    sure = square((0.1, 0.3), (0.1, 0.3)).geometry
    assert area.contains(sure) and area.area > sure.area and result.info["missing"] == 1
    assert result.buildings == [] and result.confidence < 1


def test_a_labelled_building_and_an_unsure_one_are_not_ignored(predictions: PredictionSet) -> None:
    labelled = square((0.11, 0.29), (0.11, 0.29))
    result = Missing(predictions)(IMAGE, [labelled], META)
    assert result.ignore == [] and result.buildings == [labelled] and result.info == {"missing": 0, "ignore_share": 0.0}


def test_a_tile_the_set_does_not_cover_is_left_alone(predictions: PredictionSet) -> None:
    result = Missing(predictions)(IMAGE, [], TileMeta(1, X + 5, Y, 256, 256))
    assert result.ignore == [] and result.info == {"covered": False}


def test_the_final_steps_write_the_ignore_areas_next_to_the_tiles(tmp_path: Path) -> None:
    encoded = cv2.imencode(".png", np.zeros((256, 256, 3), np.uint8))[1].tobytes()
    labels = to_pieces([square((0.5, 0.6), (0.5, 0.6))], X, Y)
    rows: list[TileInput] = [{"project_id": 1, "tile_x": x, "tile_y": Y, "image": encoded, "labels": labels} for x in (X, X + 1)]
    write_part(build_table(rows), tmp_path / "tiles" / "train-00000.parquet")
    outside = square((0.9, 1.2), (0.1, 0.2)).geometry  # reaches past the tile: cut to it

    def marks(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
        return StepResult(buildings, 1.0, ignore=[outside] if meta.tile_x == X else [])

    assert run_final(tmp_path, [marks]) == 0  # the labels did not change
    table = pq.read_table(tmp_path / "ignore.parquet").to_pylist()
    assert [(r["project_id"], r["tile_x"], r["tile_y"]) for r in table] == [(1, X, Y)]
    areas: list[BaseGeometry] = [shapely.from_wkb(g) for g in table[0]["ignore"]]
    (area,) = areas
    inside = square((0.9, 1.0), (0.1, 0.2)).geometry
    assert area.symmetric_difference(inside).area < 1e-6 * inside.area
