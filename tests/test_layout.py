import io

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import box

from pipeline.base import Building
from pipeline.layout import (
    ROW_GROUP,
    Dataset,
    add_tile_to_project,
    build_table,
    check_version,
    clip_to_tile,
    from_pieces,
    project_entry,
    to_pieces,
    write_version,
)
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


def test_tile_math_round_trips():
    assert tile_bounds(X, Y)[0] == lon(X)
    assert tile_bounds(X, Y)[3] == lat(Y)
    assert tile_id(X, Y) == "OAM-361313-199746-19"


def test_a_building_inside_the_tile_is_kept_exactly_and_not_flagged():
    b = square(X, Y, (0.2, 0.4), (0.2, 0.4))
    [p] = to_pieces([b], X, Y)
    assert p["osm_id"] == 7 and p["is_clipped"] is False
    assert shapely.from_wkb(p["geometry"]).equals_exact(b.geometry, 0)


def test_a_building_over_the_border_is_cut_and_flagged():
    [p] = to_pieces([square(X, Y, (0.8, 1.3), (0.2, 0.4))], X, Y)  # sticks out of the east edge
    g = shapely.from_wkb(p["geometry"])
    west, south, east, north = tile_bounds(X, Y)
    assert p["is_clipped"] is True
    assert g.bounds[2] == pytest.approx(east, abs=1e-12)
    assert g.area == pytest.approx(0.2 * (east - west) * 0.2 * (north - south), rel=1e-6)


def test_a_building_outside_the_tile_leaves_nothing():
    b = square(X + 1, Y, (0.1, 0.2), (0.1, 0.2))
    assert to_pieces([b], X, Y) == []
    assert clip_to_tile(b.geometry, X, Y) is None


def test_stored_pieces_survive_a_trip_through_the_steps_unchanged():
    pieces = to_pieces([square(X, Y, (0.1, 0.5), (0.1, 0.5)), square(X, Y, (0.6, 1.2), (0.6, 0.9))], X, Y)
    assert to_pieces(from_pieces(pieces), X, Y) == pieces  # so a tile the steps leave alone is written back as it was


def make_version(tmp_path, n=2500):
    rows, projects = [], {}
    for i in range(n):
        project, x, y = 100 + i // 1500, X + i // 40, Y + i % 40
        p = projects.setdefault(project, project_entry(f"Project {project} ", "Tajikistan", "HOT", "https://tiles.example/{z}/{x}/{y}"))
        add_tile_to_project(p, x, y)
        b = square(x, y, (0.2, 0.6), (0.2, 0.6))
        rows.append(
            {"project_id": project, "tile_x": x, "tile_y": y, "split": "train" if i % 5 else "test", "image": jpeg(i % 7, 32),
             "labels": to_pieces([b], x, y)}
        )
    rng = np.random.default_rng(0)
    rng.shuffle(rows)  # the writer sorts
    out = tmp_path / "v0"
    write_version(build_table(rows), projects, out, version=0, label="v0", repo="x/y")
    return out, projects


def test_a_written_version_is_valid_sorted_and_split_into_files(tmp_path):
    out, projects = make_version(tmp_path)
    assert check_version(out) == []
    ds = Dataset(root=out)
    assert len(ds) == 2500 and ds.version == 0
    assert [(f["split"], f["rows"]) for f in ds.files] == [("train", 2000), ("test", 500)]
    assert [f["path"] for f in ds.files] == ["tiles/train-00000.parquet", "tiles/test-00000.parquet"]
    keys = list(zip(*(ds.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True))
    for split in ("train", "test"):
        in_split = [keys[r] for r in ds.split_rows(split)]
        assert in_split == sorted(in_split)
    assert ds.projects[100]["name"] == "Project 100"  # the name is stripped once, in the manifest
    assert sum(p["tiles"] for p in ds.projects.values()) == 2500
    assert ROW_GROUP == 1000


def test_reading_tiles_gives_image_labels_and_meta(tmp_path):
    out, _ = make_version(tmp_path)
    ds = Dataset(root=out)
    rows = ds.split_rows("test")
    assert len(rows) == 500
    tile = next(ds.tiles([int(rows[0])]))
    assert tile.image.shape == (32, 32, 3)
    assert tile.meta.key == (tile.meta.project_id, tile.meta.tile_x, tile.meta.tile_y)
    assert tile.meta.bounds == tile_bounds(tile.meta.tile_x, tile.meta.tile_y)
    assert len(tile.buildings) == 1 and tile.buildings[0].osm_id == 7


def test_tiles_come_back_in_the_order_asked_for(tmp_path):
    out, _ = make_version(tmp_path)
    ds = Dataset(root=out)
    order = [1800, 5, 1200, 5]
    got = [t.meta.key for t in ds.tiles(order)]
    keys = list(zip(*(ds.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True))
    assert got == [keys[i] for i in order]


def test_a_dataset_needs_exactly_one_source(tmp_path):
    with pytest.raises(ValueError):
        Dataset()


def test_a_run_writes_the_next_version_with_the_steps_labels_and_can_resume(tmp_path):
    from dataclasses import replace

    from pipeline.base import StepResult
    from pipeline.run import run

    src, _ = make_version(tmp_path, n=100)

    def shift_east(image, buildings, meta):  # moves every building 0.4 tile widths east
        return StepResult([replace(b, geometry=shapely.affinity.translate(b.geometry, 0.4 * (meta.east - meta.west), 0)) for b in buildings], 1.0)

    def drop_odd_rows(image, buildings, meta):
        return StepResult(buildings, 0.0, drop=meta.tile_y % 2 == 1)

    out = tmp_path / "out"
    manifest = run(out, steps=[shift_east, drop_odd_rows], source=str(src))
    new, old = Dataset(root=out), Dataset(root=src)
    assert check_version(out) == []
    assert manifest["dataset"]["version"] == 1 and manifest["dataset"]["derived_from"]["version"] == 0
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
    def fail(image, buildings, meta) -> StepResult:
        raise AssertionError("no step may run")

    again = run(out, steps=[fail], source=str(src))
    assert again["dataset"]["tiles"] == len(new)


def test_align_shift_does_not_run_the_model_for_a_tile_without_labels(monkeypatch):
    from pipeline.base import TileMeta
    from pipeline.steps import align_shift as step

    def no_model():
        raise AssertionError("the model must not run")

    monkeypatch.setattr(step, "_session", no_model)
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    step._prefetch([image], [[]], [TileMeta(1, X, Y, 256, 256)])
    assert step._maps == {}
    result = step.align_shift(image, [], TileMeta(1, X, Y, 256, 256))
    assert result.buildings == [] and result.confidence == 1.0 and result.info == dict.fromkeys(step.INFO_KEYS)


def test_the_shift_surface_equals_trying_every_shift():
    from pipeline.steps.align_shift import _iou_surface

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
