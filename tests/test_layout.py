import io
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from numpy.typing import NDArray
from PIL import Image
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, StepResult, TileMeta
from pipeline.layout import (
    ROW_GROUP,
    Dataset,
    Piece,
    ProjectEntry,
    TileInput,
    add_tile_to_project,
    build_table,
    check_version,
    clip_to_tile,
    from_pieces,
    project_entry,
    to_pieces,
    write_part,
    write_version,
)
from pipeline.predictions import PredictionSet
from pipeline.tile import lat, lon, tile_bounds, tile_id

X, Y = 361313, 199746


def jpeg(seed: int, size: int = 256) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def square(x: int, y: int, fx: tuple[float, float], fy: tuple[float, float]) -> Building:
    """A building covering fractions fx, fy of tile (x, y), in lon/lat."""
    west, south, east, north = tile_bounds(x, y)
    w, h = east - west, north - south
    return Building(7, box(west + fx[0] * w, north - fy[1] * h, west + fx[1] * w, north - fy[0] * h))


def test_tile_math_round_trips() -> None:
    assert tile_bounds(X, Y)[0] == lon(X)
    assert tile_bounds(X, Y)[3] == lat(Y)
    assert tile_id(X, Y) == "OAM-361313-199746-19"


def test_a_building_inside_the_tile_is_kept_exactly_and_not_flagged() -> None:
    b = square(X, Y, (0.2, 0.4), (0.2, 0.4))
    [p] = to_pieces([b], X, Y)
    assert p["osm_id"] == 7 and p["is_clipped"] is False
    assert shapely.from_wkb(p["geometry"]).equals_exact(b.geometry, 0)


def test_a_building_over_the_border_is_cut_and_flagged() -> None:
    [p] = to_pieces([square(X, Y, (0.8, 1.3), (0.2, 0.4))], X, Y)  # sticks out of the east edge
    g = shapely.from_wkb(p["geometry"])
    west, south, east, north = tile_bounds(X, Y)
    assert p["is_clipped"] is True
    assert g.bounds[2] == pytest.approx(east, abs=1e-12)
    assert g.area == pytest.approx(0.2 * (east - west) * 0.2 * (north - south), rel=1e-6)


def test_a_building_outside_the_tile_leaves_nothing() -> None:
    b = square(X + 1, Y, (0.1, 0.2), (0.1, 0.2))
    assert to_pieces([b], X, Y) == []
    assert clip_to_tile(b.geometry, X, Y) is None


def test_stored_pieces_survive_a_trip_through_the_steps_unchanged() -> None:
    pieces = to_pieces([square(X, Y, (0.1, 0.5), (0.1, 0.5)), square(X, Y, (0.6, 1.2), (0.6, 0.9))], X, Y)
    assert to_pieces(from_pieces(pieces), X, Y) == pieces  # so a tile the steps leave alone is written back as it was


def make_version(tmp_path: Path, n: int = 2500, validation: bool = False) -> tuple[Path, dict[int, ProjectEntry]]:
    by_split: dict[str, list[TileInput]] = {"train": [], "test": [], **({"validation": []} if validation else {})}
    projects: dict[int, ProjectEntry] = {}
    for i in range(n):
        project, x, y = 100 + i // 1500, X + i // 40, Y + i % 40
        p = projects.setdefault(project, project_entry(f"Project {project} ", "Tajikistan", "HOT", "https://tiles.example/{z}/{x}/{y}"))
        add_tile_to_project(p, x, y)
        b = square(x, y, (0.2, 0.6), (0.2, 0.6))
        by_split["test" if i % 5 == 0 else "validation" if validation and i % 5 == 1 else "train"].append(
            {"project_id": project, "tile_x": x, "tile_y": y, "image": jpeg(i % 7, 32), "labels": to_pieces([b], x, y)}
        )
    rng = np.random.default_rng(0)
    for rows in by_split.values():
        rng.shuffle(rows)  # the writer sorts
    out = tmp_path / "v0"
    write_version({split: build_table(rows) for split, rows in by_split.items()}, projects, out, version=0, label="v0", repo="x/y")
    return out, projects


def test_a_written_version_is_valid_sorted_and_split_into_files(tmp_path: Path) -> None:
    out, _ = make_version(tmp_path)
    assert check_version(out) == []
    ds = Dataset(root=out)
    assert len(ds) == 2500 and ds.version == 0
    assert [(f["split"], f["rows"]) for f in ds.files] == [("train", 2000), ("test", 500)]
    assert [f["path"] for f in ds.files] == ["tiles/train-00000.parquet", "tiles/test-00000.parquet"]
    keys: list[tuple[int, int, int]] = list(zip(*(ds.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True))
    for split in ("train", "test"):
        in_split = [keys[int(r)] for r in ds.split_rows(split)]
        assert in_split == sorted(in_split)
    assert ds.projects[100]["name"] == "Project 100"  # the name is stripped once, in the manifest
    assert sum(p["tiles"] for p in ds.projects.values()) == 2500
    assert ROW_GROUP == 1000


def test_reading_tiles_gives_image_labels_and_meta(tmp_path: Path) -> None:
    out, _ = make_version(tmp_path)
    ds = Dataset(root=out)
    rows = ds.split_rows("test")
    assert len(rows) == 500
    tile = next(ds.tiles([int(rows[0])]))
    assert tile.image.shape == (32, 32, 3)
    assert tile.meta.key == (tile.meta.project_id, tile.meta.tile_x, tile.meta.tile_y)
    assert tile.meta.bounds == tile_bounds(tile.meta.tile_x, tile.meta.tile_y)
    assert len(tile.buildings) == 1 and tile.buildings[0].osm_id == 7


def test_tiles_come_back_in_the_order_asked_for(tmp_path: Path) -> None:
    out, _ = make_version(tmp_path)
    ds = Dataset(root=out)
    order = [1800, 5, 1200, 5]
    got = [t.meta.key for t in ds.tiles(order)]
    keys: list[tuple[int, int, int]] = list(zip(*(ds.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True))
    assert got == [keys[i] for i in order]


def test_a_dataset_needs_exactly_one_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Dataset()


def shift_east(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:  # moves every building 0.4 tile widths east; at module level so worker processes can run it
    from dataclasses import replace

    return StepResult([replace(b, geometry=shapely.affinity.translate(b.geometry, 0.4 * (meta.east - meta.west), 0)) for b in buildings], 1.0)


def drop_odd_rows(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
    return StepResult(buildings, 0.0, drop=meta.tile_y % 2 == 1)


def test_a_run_writes_the_next_version_with_the_steps_labels_and_can_resume(tmp_path: Path) -> None:
    from pipeline.run import run

    src, _ = make_version(tmp_path, n=100)
    out = tmp_path / "out"
    manifest = run(out, steps=[shift_east, drop_odd_rows], source=str(src))
    new, old = Dataset(root=out), Dataset(root=src)
    assert check_version(out) == []
    derived = manifest["dataset"].get("derived_from")
    assert manifest["dataset"]["version"] == 1 and derived is not None and derived["version"] == 0
    stored = {t.meta.key: t for t in old.tiles(range(len(old)))}
    kept = {t.meta.key: t for t in new.tiles(range(len(new)))}
    assert kept.keys() == {k for k in stored if k[2] % 2 == 0}
    for key, tile in kept.items():
        assert tile.split == stored[key].split and tile.encoded == stored[key].encoded  # the image is copied as stored
        west = shapely.from_wkb(to_pieces(tile.buildings, key[1], key[2])[0]["geometry"]).bounds[0]
        assert west > shapely.from_wkb(to_pieces(stored[key].buildings, key[1], key[2])[0]["geometry"]).bounds[0]  # moved
    assert sum(p["tiles"] for p in new.projects.values()) == len(new)
    assert len((out / "results.csv").read_text().splitlines()) == 1 + len(old)  # a row for every tile that was run
    # a second run finds every file finished and runs no step
    def fail(image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
        raise AssertionError("no step may run")

    again = run(out, steps=[fail], source=str(src))
    assert again["dataset"]["tiles"] == len(new)


def test_keep_validation_leaves_the_validation_split_as_it_is(tmp_path: Path) -> None:
    from pipeline.run import KEEP_AS_IS, run

    src, _ = make_version(tmp_path, n=100, validation=True)
    old = Dataset(root=src)
    stored = {t.meta.key: t for t in old.tiles(range(len(old)))}
    validation = {k for k, t in stored.items() if t.split == "validation"}
    for name, rows in (("all", None), ("some", [int(r) for r in old.split_rows("validation")[::2]] + [int(r) for r in old.split_rows("train")[:5]])):
        out = tmp_path / name
        run(out, steps=[shift_east, drop_odd_rows], source=str(src), rows=rows, workers=1, keep_as_is=KEEP_AS_IS)
        new = Dataset(root=out)
        assert check_version(out) == []
        kept = {t.meta.key: t for t in new.tiles(range(len(new)))}
        got = {k for k, t in kept.items() if t.split == "validation"}
        assert got == (validation if rows is None else {k for i, k in enumerate(stored) if i in rows and k in validation})  # stored is in row order
        for key in got:  # not moved, not dropped (half of them have an odd tile_y)
            assert kept[key].encoded == stored[key].encoded and kept[key].buildings == stored[key].buildings
        assert all(k[2] % 2 == 0 for k, t in kept.items() if t.split != "validation")  # the steps ran on the rest
        results = (out / "results.csv").read_text()
        assert not any(f"{k[0]},{k[1]},{k[2]}," in results for k in got)


def test_a_run_cleans_the_validation_split_by_default(tmp_path: Path) -> None:
    from pipeline.run import run

    src, _ = make_version(tmp_path, n=100, validation=True)
    run(tmp_path / "out", steps=[shift_east, drop_odd_rows], source=str(src), workers=1)
    new = Dataset(root=tmp_path / "out")
    assert check_version(tmp_path / "out") == []
    kept = [t for t in new.tiles(range(len(new))) if t.split == "validation"]
    assert kept and all(t.meta.tile_y % 2 == 0 for t in kept)  # the steps ran on it


@pytest.fixture
def predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PredictionSet:
    """A prediction set with one building on tile (X, Y), and none on (X + 1, Y), read through the hub download."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from predictions.format import polygon_table

    predicted = square(X, Y, (0.4, 0.6), (0.4, 0.6)).geometry
    keys = {"project_id": pa.array([1, 1], pa.int32()), "tile_id": pa.array([tile_id(X, Y), tile_id(X + 1, Y)]), "split": pa.array(["train", "train"])}
    table = polygon_table(keys, np.array([[X, Y], [X + 1, Y]]), [[(1, shapely.to_wkb(predicted), 0.9, False)], []])
    path = tmp_path / "polygons.parquet"
    pq.write_table(table, path)

    def download(*args: object, **kwargs: object) -> str:
        return str(path)

    monkeypatch.setattr("pipeline.predictions.hf_hub_download", download)
    return PredictionSet("test")


def test_a_prediction_set_gives_the_buildings_of_a_tile_by_its_key(predictions: PredictionSet) -> None:
    mask = predictions.mask(TileMeta(1, X, Y, 256, 256))
    assert mask.shape == (256, 256) and mask[128, 128] and mask.mean() == pytest.approx(0.04, abs=0.005)
    assert not predictions.mask(TileMeta(1, X + 1, Y, 256, 256)).any()  # covered, with no building
    assert (1, X + 2, Y) not in predictions
    with pytest.raises(KeyError, match="no tile"):
        predictions.mask(TileMeta(1, X + 2, Y, 256, 256))


def test_align_shift_measures_the_shift_against_the_predictions(predictions: PredictionSet) -> None:
    from pipeline.base import TileMeta
    from pipeline.steps.align_shift import INFO_KEYS, AlignShift

    step, image, meta = AlignShift(predictions), np.zeros((256, 256, 3), dtype=np.uint8), TileMeta(1, X, Y, 256, 256)
    label = square(X, Y, (0.4, 0.6), (0.4, 0.6))
    result = step(image, [label], meta)
    assert result.info["east_m"] == 0.0 and result.info["north_m"] == 0.0 and result.confidence > 0.9  # already lined up
    west, _, east, _ = tile_bounds(X, Y)
    east_of_it = Building(7, shapely.affinity.translate(label.geometry, 0.01 * (east - west)))
    moved = step(image, [east_of_it], meta)
    east_m, iou_before, iou_after = moved.info["east_m"], moved.info["iou_before"], moved.info["iou_after"]
    assert isinstance(east_m, float) and isinstance(iou_before, float) and isinstance(iou_after, float)
    assert east_m < 0 and iou_after > iou_before  # the labels are east of the building: move them west
    assert step(image, [], meta).info == dict.fromkeys(INFO_KEYS)  # no labels: nothing to measure, and the set is not even read


def test_the_shift_surface_equals_trying_every_shift() -> None:
    from pipeline.steps.align_shift import (
        _iou_surface,  # pyright: ignore[reportPrivateUsage]  # the surface is what is compared
    )

    rng = np.random.default_rng(1)
    k, h, w = 5, 40, 48
    for density in (0.0, 0.05, 0.4):
        om = rng.random((h + 2 * k, w + 2 * k)) < density
        pm = rng.random((h, w)) < density
        expected = np.full((2 * k + 1, 2 * k + 1), np.nan)
        for a, dy in enumerate(range(-k, k + 1)):
            for b, dx in enumerate(range(-k, k + 1)):
                win = om[k - dy : k - dy + h, k - dx : k - dx + w]
                if (win | pm).sum():
                    expected[a, b] = (win & pm).sum() / (win | pm).sum()
        np.testing.assert_allclose(_iou_surface(om, pm, k), expected, rtol=0, atol=1e-12, equal_nan=True)


def _building_across(x: int, y: int) -> Building:
    """A building over the east border of tile (x, y): 0.3 of a tile on the east side of it, 0.3 on the west side of the next."""
    west, south, east, north = tile_bounds(x, y)
    w, h = east - west, north - south
    return Building(9, box(east - 0.3 * w, north - 0.6 * h, east + 0.3 * w, north - 0.4 * h))


def test_weighted_median_and_smoothing() -> None:
    from pipeline.realign import smooth, weighted_median

    assert weighted_median([3.0, 1.0, 2.0], [1, 1, 1]) == 2.0
    assert weighted_median([0.0, 5.0], [1, 3]) == 5.0
    measured = {(1, 10, 10): ((2.0, -1.0), 0.8), (1, 11, 10): ((2.0, -1.0), 0.8), (1, 12, 12): ((9.0, 9.0), 0.1)}
    out = smooth(measured, {(1, 10, 10), (1, 11, 11), (1, 20, 20), (1, 12, 12)})
    assert out[(1, 10, 10)] == (2.0, -1.0) and out[(1, 11, 11)] == (2.0, -1.0)  # a tile without a measurement borrows
    assert (1, 20, 20) not in out  # nothing near it
    assert (1, 12, 12) not in out  # a lone poor match is not believed


@pytest.mark.parametrize("east_m", [12.0, 40.0])
def test_a_building_across_a_border_moves_as_one_even_into_the_next_tile(tmp_path: Path, east_m: float) -> None:
    import csv

    import pyarrow.parquet as pq

    from pipeline.realign import (
        _degrees,  # pyright: ignore[reportPrivateUsage]  # the shift in degrees is what is compared
        realign,
    )

    building = _building_across(X, Y)
    rows: list[TileInput] = [
        {"project_id": 1, "tile_x": x, "tile_y": Y, "image": jpeg(x, 32), "labels": to_pieces([building], x, Y)}
        for x in (X, X + 1, X + 2)
    ]  # the third tile has no part of the building
    stage = tmp_path / "stage"
    write_part(build_table(rows), stage / "tiles" / "train-00000.parquet")
    # only the first tile measured a shift; the second borrows it from its neighbour, and the third is too far to see either
    with (tmp_path / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["project_id", "tile_x", "tile_y", "dropped", "dropped_by", "align_shift_confidence", "align_shift_info"])
        w.writerow([1, X, Y, False, "", 0.9, json.dumps({"iou_before": 0.3, "iou_after": 0.9, "east_m": east_m, "north_m": 0.0})])
    stats = realign(stage, tmp_path / "out", tmp_path / "results.csv")
    assert stats["buildings_moved"] == 1 and stats["across_tiles"] == 1
    got: dict[int, list[Piece]] = {r["tile_x"]: r["labels"] for r in pq.read_table(tmp_path / "out" / "tiles" / "train-00000.parquet").to_pylist()}
    dx, dy = _degrees((east_m, 0.0), X, Y)
    expected = shapely.affinity.translate(building.geometry, dx, dy)
    pieces: list[BaseGeometry] = [shapely.from_wkb(p["geometry"]) for x in got for p in got[x]]
    whole = shapely.union_all(pieces)
    assert whole.symmetric_difference(expected).area < 1e-12 * expected.area  # moved as one, nothing lost or torn
    assert got[X + 2] == []  # it did not reach the third tile
    for x in (X, X + 1):  # each piece is cut to its tile
        for p in got[x]:
            piece: BaseGeometry = shapely.from_wkb(p["geometry"])
            assert piece.within(box(*tile_bounds(x, Y)).buffer(1e-9))
    if east_m == 40.0:
        assert got[X] == [] and len(got[X + 1]) == 1  # all of it moved into the next tile


def test_a_run_without_measured_shifts_leaves_the_labels_alone(tmp_path: Path) -> None:
    from pipeline.realign import realign

    rows: list[TileInput] = [{"project_id": 1, "tile_x": X, "tile_y": Y, "image": jpeg(1, 32), "labels": to_pieces([_building_across(X, Y)], X, Y)}]
    write_part(build_table(rows), tmp_path / "stage" / "tiles" / "train-00000.parquet")
    stats = realign(tmp_path / "stage", tmp_path / "out", tmp_path / "missing.csv")
    assert stats["buildings_moved"] == 0 and stats["files_rewritten"] == 0
    assert (tmp_path / "out" / "tiles" / "train-00000.parquet").read_bytes() == (tmp_path / "stage" / "tiles" / "train-00000.parquet").read_bytes()
