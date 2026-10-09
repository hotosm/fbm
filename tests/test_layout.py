import io

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import box

from pipeline.layout import (
    ROW_GROUP,
    Dataset,
    add_tile_to_project,
    build_table,
    buildings_from_geojson,
    check_version,
    clip_to_tile,
    geojson_from_buildings,
    image_format,
    project_entry,
    write_version,
)
from pipeline.tile import lat, lon, tile_bounds, tile_id

X, Y = 361313, 199746


def jpeg(seed: int, size: int = 256) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


def square(x: int, y: int, fx: tuple[float, float], fy: tuple[float, float]) -> dict:
    """A feature covering fractions fx, fy of tile (x, y), in lon/lat."""
    west, south, east, north = tile_bounds(x, y)
    w, h = east - west, north - south
    g = box(west + fx[0] * w, north - fy[1] * h, west + fx[1] * w, north - fy[0] * h)
    return {"type": "Feature", "properties": {"osm_id": 7, "version": 3, "tags": {"building": "yes"}}, "geometry": shapely.geometry.mapping(g)}


def collection(*features: dict) -> dict:
    return {"type": "FeatureCollection", "features": list(features)}


def test_tile_math_round_trips():
    assert tile_bounds(X, Y)[0] == lon(X)
    assert tile_bounds(X, Y)[3] == lat(Y)
    assert tile_id(X, Y) == "OAM-361313-199746-19"


def test_image_format_is_read_from_the_bytes():
    assert image_format(jpeg(0)) == "jpeg"
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="PNG")
    assert image_format(buf.getvalue()) == "png"
    with pytest.raises(ValueError):
        image_format(b"nope")


def test_a_building_inside_the_tile_is_kept_exactly_and_not_flagged():
    f = square(X, Y, (0.2, 0.4), (0.2, 0.4))
    [b] = buildings_from_geojson(collection(f), X, Y)
    assert b["osm_id"] == 7 and b["is_clipped"] is False
    assert shapely.from_wkb(b["geometry"]).equals_exact(shapely.geometry.shape(f["geometry"]), 0)


def test_a_building_over_the_border_is_cut_and_flagged():
    f = square(X, Y, (0.8, 1.3), (0.2, 0.4))  # sticks out of the east edge
    [b] = buildings_from_geojson(collection(f), X, Y)
    g = shapely.from_wkb(b["geometry"])
    west, south, east, north = tile_bounds(X, Y)
    assert b["is_clipped"] is True
    assert g.bounds[2] == pytest.approx(east, abs=1e-12)
    assert g.area == pytest.approx(0.2 * (east - west) * 0.2 * (north - south), rel=1e-6)


def test_a_building_outside_the_tile_leaves_nothing():
    assert buildings_from_geojson(collection(square(X + 1, Y, (0.1, 0.2), (0.1, 0.2))), X, Y) == []
    assert clip_to_tile(shapely.geometry.shape(square(X + 1, Y, (0.1, 0.2), (0.1, 0.2))["geometry"]), X, Y) is None


def test_geojson_round_trip_keeps_osm_id_and_geometry():
    buildings = buildings_from_geojson(collection(square(X, Y, (0.1, 0.5), (0.1, 0.5)), square(X, Y, (0.6, 1.2), (0.6, 0.9))), X, Y)
    again = buildings_from_geojson(geojson_from_buildings(buildings), X, Y)
    assert again == buildings


def make_version(tmp_path, n=2500):
    rows, projects = [], {}
    for i in range(n):
        project, x, y = 100 + i // 1500, X + i // 40, Y + i % 40
        p = projects.setdefault(project, project_entry(f"Project {project} ", "Tajikistan", "HOT", "https://tiles.example/{z}/{x}/{y}"))
        add_tile_to_project(p, x, y)
        f = square(x, y, (0.2, 0.6), (0.2, 0.6))
        rows.append(
            {"project_id": project, "tile_x": x, "tile_y": y, "split": "train" if i % 5 else "test", "image": jpeg(i % 7, 32),
             "image_format": "jpeg", "labels": buildings_from_geojson(collection(f), x, y)}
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
    assert [f["rows"] for f in ds.files] == [2500]
    keys = list(zip(*(ds.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True))
    assert keys == sorted(keys)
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
    assert len(tile.buildings) == 1 and tile.buildings[0]["osm_id"] == 7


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
