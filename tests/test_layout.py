import io
from pathlib import Path

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import box

from pipeline.base import Building, TileMeta
from pipeline.layout import (
    ROW_GROUP,
    Dataset,
    ProjectEntry,
    TileInput,
    add_tile_to_project,
    build_table,
    check_version,
    clip_to_tile,
    from_pieces,
    project_entry,
    to_pieces,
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


def test_the_shift_surfaces_equal_trying_every_shift() -> None:
    from pipeline.steps.global_shift import (
        _surfaces,  # pyright: ignore[reportPrivateUsage]  # the surfaces are what is compared
    )

    rng = np.random.default_rng(1)
    k, h, w = 5, 40, 48
    for density in (0.0, 0.05, 0.4):
        om = rng.random((h + 2 * k, w + 2 * k)) < density
        pm = rng.random((h, w)) < density
        overlap, union = np.zeros((2 * k + 1, 2 * k + 1)), np.zeros((2 * k + 1, 2 * k + 1))
        for a, dy in enumerate(range(-k, k + 1)):
            for b, dx in enumerate(range(-k, k + 1)):
                win = om[k - dy : k - dy + h, k - dx : k - dx + w]
                overlap[a, b], union[a, b] = (win & pm).sum(), (win | pm).sum()
        got_overlap, got_union = _surfaces(om, pm, k)
        np.testing.assert_allclose(got_overlap, overlap, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got_union, union, rtol=0, atol=1e-12)


def test_measure_finds_how_far_the_labels_have_to_move(predictions: PredictionSet) -> None:
    from pipeline.layout import Tile
    from pipeline.steps.global_shift import best_shift, measure

    meta = TileMeta(1, X, Y, 256, 256)
    west, _, east, _ = tile_bounds(X, Y)
    label = square(X, Y, (0.4, 0.6), (0.4, 0.6))
    lined_up = Tile(np.zeros((256, 256, 3), dtype=np.uint8), [label], meta)
    assert best_shift(measure([lined_up], predictions, k=10)) == (0, 0)
    east_of_it = Building(7, shapely.affinity.translate(label.geometry, 6 * (east - west) / 256))  # 6 px east
    surface = measure([Tile(lined_up.image, [east_of_it], meta)], predictions, k=10)
    assert best_shift(surface) == (-6, 0)  # move it 6 px west
    assert measure([Tile(lined_up.image, [], meta)], predictions, k=10).max() == 0  # no labels: nothing to measure


def _building_across(x: int, y: int) -> Building:
    """A building over the east border of tile (x, y): 0.3 of a tile on the east side of it, 0.3 on the west side of the next."""
    west, south, east, north = tile_bounds(x, y)
    w, h = east - west, north - south
    return Building(9, box(east - 0.3 * w, north - 0.6 * h, east + 0.3 * w, north - 0.4 * h))


@pytest.mark.parametrize("east_px", [30.0, 200.0])
def test_a_building_across_a_border_moves_as_one_even_into_the_next_tile(east_px: float) -> None:
    from pipeline.steps.global_shift import _degrees, shift_project  # pyright: ignore[reportPrivateUsage]  # the shift in degrees is what is compared

    building = _building_across(X, Y)
    tiles = {(15857, x, Y): to_pieces([building], x, Y) for x in (X, X + 1, X + 2)}  # the third tile has no part of the building
    got = shift_project(tiles, (east_px, 0.0))
    assert got.keys() == tiles.keys()
    dx, dy = _degrees((east_px, 0.0), X, Y)
    expected = shapely.affinity.translate(building.geometry, dx, dy)
    whole = shapely.union_all([shapely.from_wkb(p["geometry"]) for pieces in got.values() for p in pieces])
    assert whole.symmetric_difference(expected).area < 1e-12 * expected.area  # moved as one, nothing lost or torn
    for (_, x, y), pieces in got.items():  # each piece is cut to its tile
        for p in pieces:
            assert shapely.from_wkb(p["geometry"]).within(box(*tile_bounds(x, y)).buffer(1e-9))
    if east_px == 200.0:
        assert got[(15857, X, Y)] == [] and len(got[(15857, X + 1, Y)]) == 1 and len(got[(15857, X + 2, Y)]) == 1


def test_a_building_that_leaves_the_tiles_of_the_project_is_dropped() -> None:
    from pipeline.steps.global_shift import shift_project

    tiles = {(15857, X, Y): to_pieces([_building_across(X, Y)], X, Y), (15857, X + 1, Y): to_pieces([_building_across(X, Y)], X + 1, Y)}
    assert shift_project(tiles, (1000.0, 0.0)) == {key: [] for key in tiles}


def test_a_run_moves_only_the_labels_of_the_projects_with_a_shift(tmp_path: Path) -> None:
    from pipeline.run import run
    from pipeline.steps.global_shift import SHIFTS

    building = square(X, Y, (0.4, 0.6), (0.4, 0.6))
    projects = {project: project_entry(f"Project {project}", "Colombia", "HOT", "https://tiles.example/{z}/{x}/{y}") for project in (*SHIFTS, 100)}
    rows: list[TileInput] = []
    for project, info in projects.items():
        for i in range(3):
            add_tile_to_project(info, X + i, Y)
            rows.append({"project_id": project, "tile_x": X + i, "tile_y": Y, "image": jpeg(i, 32), "labels": to_pieces([replace_geometry(building, X + i, Y)], X + i, Y)})
    src = tmp_path / "v1"
    write_version({"train": build_table(rows)}, projects, src, version=1.0, label="v1.0", repo="x/y")

    out = tmp_path / "build" / "v1.1"
    (src / "ignore.parquet").write_bytes(b"areas")
    manifest = run(src, tmp_path / "build", 1.1)
    old, new = Dataset(root=src), Dataset(root=out)
    assert check_version(out) == []
    assert manifest["dataset"]["version"] == 1.1 and len(new) == len(old) and new.projects.keys() == old.projects.keys()
    assert (out / "ignore.parquet").read_bytes() == b"areas"  # as it was
    assert manifest["dataset"].get("derived_from") == {"version": 1.0, "steps": ["global_shift"]}  # a source with no history is where it starts
    before = {t.meta.key: t for t in old.tiles(range(len(old)))}
    after = {t.meta.key: t for t in new.tiles(range(len(new)))}
    images = {name: {(r["project_id"], r["tile_x"], r["tile_y"]): r["image"] for r in ds.rows(range(len(ds)))} for name, ds in (("old", old), ("new", new))}
    assert images["new"] == images["old"]  # the images are copied as stored
    for key, tile in after.items():
        if key[0] in SHIFTS:
            moved = shapely.from_wkb(to_pieces(tile.buildings, key[1], key[2])[0]["geometry"]).bounds
            was = shapely.from_wkb(to_pieces(before[key].buildings, key[1], key[2])[0]["geometry"]).bounds
            west, south, east, north = tile_bounds(key[1], key[2])
            assert moved[0] - was[0] == pytest.approx(SHIFTS[key[0]][0] * (east - west) / 256, abs=1e-9)  # each project by its own shift
            assert moved[3] - was[3] == pytest.approx(SHIFTS[key[0]][1] * (north - south) / 256, abs=1e-9)
        else:
            assert tile.buildings == before[key].buildings


def replace_geometry(b: Building, x: int, y: int) -> Building:
    """`b`, which `square` made for tile (X, Y), as the same fractions of tile (x, y)."""
    west, _, _, north = tile_bounds(X, Y)
    west2, _, _, north2 = tile_bounds(x, y)
    return Building(b.osm_id, shapely.affinity.translate(b.geometry, west2 - west, north2 - north))


def test_the_audit_makes_the_next_version_with_the_ignore_file_it_writes(tmp_path: Path) -> None:
    from pipeline.audit import run

    projects = {1: project_entry("Project 1", "Colombia", "HOT", "https://tiles.example/{z}/{x}/{y}")}
    add_tile_to_project(projects[1], X, Y)
    rows: list[TileInput] = [{"project_id": 1, "tile_x": X, "tile_y": Y, "image": jpeg(0, 32), "labels": to_pieces([], X, Y)}]
    src = tmp_path / "v1.0"
    write_version({"train": build_table(rows)}, projects, src, version=1.0, label="v1.0", repo="x/y")
    audited: list[Path] = []

    def audit(version_dir: Path) -> None:
        audited.append(version_dir)
        (version_dir / "ignore.parquet").write_bytes(b"areas")

    manifest = run(src, tmp_path / "build", 1.1, audit)
    out = tmp_path / "build" / "v1.1"
    assert audited == [out] and check_version(out) == [] and (out / "ignore.parquet").read_bytes() == b"areas"
    assert manifest["dataset"]["version"] == 1.1 and manifest["dataset"].get("derived_from") == {"version": 1.0, "steps": ["audit"]}
    assert "ignore.parquet" in (out / "README.md").read_text()  # the card is written again after the audit
