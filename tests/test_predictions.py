import importlib
import io
import json
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from numpy.typing import NDArray
from PIL import Image
from shapely.geometry import Polygon, box

from pipeline.base import Building
from pipeline.layout import (
    ProjectEntry,
    TileInput,
    add_tile_to_project,
    build_table,
    open_dataset,
    project_entry,
    to_pieces,
    write_version,
)
from pipeline.tile import tile_bounds
from predictions.format import CELL, LEVELS, SIZE, pack, to_levels, unpack
from predictions.geo import lonlat, vectorise
from predictions.manifest import DatasetEntry, add_metrics, add_prediction
from predictions.model import REGISTRY, Instances, Prediction, PredictionModel, Work
from predictions.run import run
from predictions.score import Labels, label_dataset, label_source, polis, score_set
from predictions.tiles import TileStream
from predictions.verify import verify

importlib.import_module("predictions.models")  # registers the models

X, Y = 361313, 199746


def test_levels_round_to_the_nearest_and_stay_in_range() -> None:
    p = np.array([-0.2, 0.0, 0.017, 0.5, 1.0, 1.4], np.float32)
    assert to_levels(p).tolist() == [0, 0, 1, 16, 31, 31]


def test_a_packed_cell_has_the_size_the_viewer_expects_and_decodes_with_the_viewers_algorithm() -> None:
    levels = np.random.default_rng(0).integers(0, LEVELS, (3, SIZE * SIZE), dtype=np.uint8)
    cells = pack(levels)
    assert cells.shape == (3, CELL) and CELL == 40960

    def viewer_unpack(b: bytes, bits: int = 5) -> NDArray[np.uint8]:  # port of hot-map/map-inspector/src/core/quant.ts
        out, mask = np.zeros(SIZE * SIZE, np.uint8), (1 << bits) - 1
        for i in range(SIZE * SIZE):
            bit = i * bits
            byte = bit >> 3
            word = (b[byte] << 8) | (b[byte + 1] if byte + 1 < len(b) else 0)
            out[i] = (word >> (16 - bits - (bit & 7))) & mask
        return out

    for i in range(3):
        cell = cells[i].tobytes()
        assert (unpack(cell) == levels[i]).all() and (viewer_unpack(cell) == levels[i]).all()


def test_a_label_map_becomes_polygons_in_lon_lat_cut_to_the_tile() -> None:
    labels = np.zeros((SIZE, SIZE), np.int32)
    labels[40:80, 50:90] = 1  # inside the tile
    labels[200:256, 0:30] = 2  # on the border
    score = np.full((SIZE, SIZE), 0.5, np.float32)
    score[labels == 1] = 0.9
    found = vectorise(labels, score, X, Y, simplify_px=1.0)
    assert [i for i, *_ in found.instances] == [1, 2] and found.foreground_px == 40 * 40 + 56 * 30
    west, south, east, north = tile_bounds(X, Y)
    for (_, wkb, s, clipped), want_score, want_clipped in zip(found.instances, (0.9, 0.5), (False, True), strict=True):
        w, s_, e, n = shapely.from_wkb(wkb).bounds
        assert west <= w < e <= east and south <= s_ < n <= north  # lon/lat inside the tile
        assert s == pytest.approx(want_score) and clipped == want_clipped
    inside = shapely.from_wkb(found.instances[0][1])
    assert inside.area / ((east - west) * (north - south)) == pytest.approx(40 * 40 / SIZE**2, rel=0.02)
    assert vectorise(np.zeros((SIZE, SIZE), np.int32), score, X, Y, 1.0).instances == []


def test_regular_outlines_are_valid_square_and_do_not_overlap():
    from predictions import regular

    labels = np.zeros((SIZE, SIZE), np.int32)
    labels[40:80, 50:90] = 1
    labels[40:80, 90:120] = 2  # shares a wall with 1
    labels[200:256, 0:30] = 3  # on the border
    found = vectorise(labels, np.ones((SIZE, SIZE), np.float32), X, Y, 1.0, regularise=regular.DEFAULT)
    by_id = {k: (shapely.from_wkb(wkb), border) for k, wkb, _, border in found.instances}  # larger first, as the overlaps are resolved
    assert sorted(by_id) == [1, 2, 3] and [by_id[k][1] for k in (1, 2, 3)] == [False, False, True]
    shapes = [by_id[k][0] for k in (1, 2, 3)]
    assert all(g.is_valid for g in shapes) and shapes[0].intersection(shapes[1]).area < 1e-6 * shapes[0].area
    outline = dict(regular.outlines(labels))[1]
    assert len(shapely.get_coordinates(outline)) == 5 and outline.area == pytest.approx(40 * 40, rel=0.05)  # a square box


class Squares(PredictionModel):
    """Finds the white squares of a tile; for the tests."""

    key = "squares"
    channels: ClassVar[tuple[str, ...]] = ("mask", "boundary")

    def load(self, device: str | None = None) -> None:
        pass

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        mask = tiles.mean(axis=3, dtype=np.float32) / np.float32(255)
        return Prediction({"mask": mask, "boundary": 1 - mask}, (mask * 255).astype(np.uint8))

    def instances(self, work: Work) -> Instances:
        _, labels = cv2.connectedComponents((work > 127).astype(np.uint8))
        return Instances(labels.astype(np.int32), work.astype(np.float32) / np.float32(255))

    def provenance(self) -> dict[str, str]:
        return {"repo": "test/squares", "revision": "abc", "description": "squares", "postprocess": json.dumps({"threshold": 127}), "score": "mean brightness"}


def squares_jpeg(shift: int) -> bytes:
    arr = np.zeros((SIZE, SIZE, 3), np.uint8)
    arr[20:60, 20 + shift : 60 + shift] = 255
    arr[100:140, 150:200] = 255
    arr[200:256, 0:40] = 255  # touches the border
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


@pytest.fixture
def dataset_folder(tmp_path: Path) -> Path:
    by_split: dict[str, list[TileInput]] = {"train": [], "validation": []}
    projects: dict[int, ProjectEntry] = {}
    for i, (project, dx, dy) in enumerate([(101, 3, 1), (100, 0, 0), (101, 2, 0), (100, 1, 0), (100, 0, 1), (101, 3, 0), (100, 2, 2)]):
        x, y = X + dx, Y + dy
        add_tile_to_project(projects.setdefault(project, project_entry(f"P{project}", "Nepal", "HOT", "https://t/{z}/{x}/{y}")), x, y)
        by_split["validation" if i % 3 == 2 else "train"].append({"project_id": project, "tile_x": x, "tile_y": y, "image": squares_jpeg(i), "labels": to_pieces([], x, y)})
    out = tmp_path / "v0"
    write_version({s: build_table(r) for s, r in by_split.items()}, projects, out, version=0, label="v0 test", repo="x/y")
    return out


def test_a_run_writes_both_files_in_output_order_and_reads_back_clean(dataset_folder: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    stream = TileStream(open_dataset(str(dataset_folder)))
    report = run(Squares(), stream, out, "squares", str(dataset_folder), batch=3, workers=2)
    assert report.tiles == 7 and report.polygons == 21 and report.tiles_with_polygons == 7  # three squares on every tile
    assert verify(report.channels_file.parent, stream, Squares()) == []
    channels, polygons = pq.read_table(report.channels_file), pq.read_table(report.polygons_file)
    keys = list(zip(channels["project_id"].to_pylist(), channels["tile_id"].to_pylist(), strict=True))
    assert keys == [(100, f"OAM-{X}-{Y}-19"), (100, f"OAM-{X}-{Y + 1}-19"), (100, f"OAM-{X + 1}-{Y}-19"), (100, f"OAM-{X + 2}-{Y + 2}-19"), (101, f"OAM-{X + 2}-{Y}-19"), (101, f"OAM-{X + 3}-{Y}-19"), (101, f"OAM-{X + 3}-{Y + 1}-19")]
    assert set(channels["split"].to_pylist()) == {"train", "validation"} and polygons["tile_id"].to_pylist() == channels["tile_id"].to_pylist()
    cell = channels["mask"][0].as_py()
    levels = unpack(cell).reshape(SIZE, SIZE)
    assert levels[40, 40] == LEVELS - 1 and levels[5, 5] == 0  # white square, black background
    raw_meta = pq.read_schema(report.channels_file).metadata
    assert raw_meta is not None
    meta = {k.decode(): v.decode() for k, v in raw_meta.items()}
    assert (meta["size"], meta["levels"], meta["channels"]) == ("256", "32", "mask,boundary")
    assert sum(i["is_clipped"] for tile in polygons["instances"].to_pylist() for i in tile) == 7  # one square on every tile touches the border
    assert pq.read_metadata(report.channels_file).num_row_groups == 1 and pq.read_metadata(report.polygons_file).row_group(0).column(0).has_offset_index


def test_a_sample_is_spread_over_the_dataset_and_a_second_run_reuses_finished_parts(dataset_folder: Path, tmp_path: Path) -> None:
    stream = TileStream(open_dataset(str(dataset_folder)), sample=3)
    assert len(stream) == 3 and stream.order[0] == TileStream(open_dataset(str(dataset_folder))).order[0]
    first = run(Squares(), stream, tmp_path, "s", str(dataset_folder), workers=1)
    part = tmp_path / ".work" / "s" / "channels" / "part-0000.parquet"
    stamp = part.stat().st_mtime_ns
    second = run(Squares(), stream, tmp_path, "s", str(dataset_folder), workers=1)
    assert part.stat().st_mtime_ns == stamp and second.tiles == first.tiles  # the part was not computed again


def test_the_manifest_gets_the_entries_and_published_ids_are_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    dataset: DatasetEntry = {"repo": "x/y", "revision": "v0", "label": "v0", "tiles": 7, "commit": "c"}
    add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m", model=Squares(), trained_on="v0", prediction_id="p", label="P")
    manifest = json.loads(path.read_text())
    assert manifest["predictions"]["p"] == {"label": "P", "model": "m", "dataset": "v0", "channels": ["mask", "boundary"], "file": "predictions/p/channels.parquet", "polygons": "predictions/p/polygons.parquet"}
    assert manifest["models"]["m"] == {"repo": "test/squares", "revision": "abc", "trained_on": "v0"}
    with pytest.raises(SystemExit, match="exists"):
        add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m2", model=Squares(), trained_on="v0", prediction_id="p", label="again")
    with pytest.raises(SystemExit, match="not in `datasets`"):
        add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m3", model=Squares(), trained_on="elsewhere", prediction_id="q", label="Q")


def test_every_registered_model_declares_valid_channels_and_a_grid() -> None:
    assert {"by-dataset", "unet"} <= set(REGISTRY)
    for cls in REGISTRY.values():
        assert cls.channels and set(cls.channels) <= {"mask", "boundary", "contact"} and cls.grid >= SIZE and cls.simplify_px >= 0


# ---------------------------------------------------------------- scores


def square_buildings(shift: int, x: int, y: int) -> list[Building]:
    """The white squares of `squares_jpeg(shift)` as labels."""
    boxes = [(20, 60, 20 + shift, 60 + shift), (100, 140, 150, 200), (200, 256, 0, 40)]  # rows, columns
    return [Building(i, Polygon(lonlat(np.array([(c0, r0), (c1, r0), (c1, r1), (c0, r1)]), x, y, SIZE))) for i, (r0, r1, c0, c1) in enumerate(boxes)]


@pytest.fixture
def labelled(tmp_path: Path) -> dict[str, Path]:
    """Two dataset versions of the same three tiles: v0 labels every square, v1 drops the second tile and the middle square of the third."""
    versions: dict[str, Path] = {}
    for version, keep in (("v0", {0, 1, 2}), ("v1", {0, 2})):
        rows: list[TileInput] = []
        projects: dict[int, ProjectEntry] = {}
        for i in range(3):
            x, y = X + i, Y
            add_tile_to_project(projects.setdefault(100, project_entry("P", "Nepal", "HOT", "https://t/{z}/{x}/{y}")), x, y)
            buildings = square_buildings(i, x, y)
            if version == "v1" and i == 2:
                buildings = [buildings[0], buildings[2]]
            if i in keep:
                rows.append({"project_id": 100, "tile_x": x, "tile_y": y, "image": squares_jpeg(i), "labels": to_pieces(buildings, x, y)})
        out = tmp_path / version
        write_version({"train": build_table(rows)}, projects, out, version=int(version[1:]), label=version, repo="x/y")
        versions[version] = out
    return versions


def test_polis_is_the_mean_distance_of_the_vertices_to_the_other_outline() -> None:
    a, b = box(0, 0, 1, 1), box(1, 0, 2, 1)
    assert polis(a, a) == 0 and polis(a, b) == pytest.approx(0.5)


def test_a_set_is_scored_into_its_own_file_per_label_version_and_the_set_is_left_alone(labelled: dict[str, Path], tmp_path: Path) -> None:
    stream = TileStream(open_dataset(str(labelled["v0"])))
    report = run(Squares(), stream, tmp_path, "s", str(labelled["v0"]), workers=2)
    before = report.channels_file.read_bytes()
    dataset, key = label_dataset(str(labelled["v0"]))
    assert key == "v0"
    done = score_set(report.channels_file.parent, Labels(dataset), key, label_source(dataset), workers=2)
    assert done.file == tmp_path / "metrics" / "s" / "v0.parquet" and done.scored == 3 and report.channels_file.read_bytes() == before
    out = pq.read_table(done.file)
    assert out.schema.metadata is not None
    assert out.schema.names[:3] == ["project_id", "tile_id", "split"] and json.loads(out.schema.metadata[b"scores"])["dataset"] == "v0"
    assert out["tile_id"].to_pylist() == pq.read_table(report.channels_file, columns=["tile_id"])["tile_id"].to_pylist()
    assert out["buildings_labeled"].to_pylist() == [3, 3, 3] and out["buildings_found"].to_pylist() == [3, 3, 3]
    assert min(out["f1"].to_pylist()) > 0.97 and min(out["iou"].to_pylist()) > 0.95 and min(out["pq"].to_pylist()) > 0.9
    assert max(out["polis"].to_pylist()) < 1.0  # a pixel is 0.3 m
    poly = out["polymetrics"].to_pylist()[0]
    assert (poly["tp"], poly["fp"], poly["fn"]) == (3, 0, 0) and poly["f1"] == pytest.approx(1.0) and poly["map_50"] == pytest.approx(1.0)
    score_set(report.channels_file.parent, Labels(dataset), key, label_source(dataset), workers=2)  # again: replaces the file
    assert pq.read_table(done.file).equals(out)


def test_a_tile_the_label_version_lacks_is_not_in_its_file_and_the_split_is_the_versions(labelled: dict[str, Path], tmp_path: Path) -> None:
    stream = TileStream(open_dataset(str(labelled["v0"])))
    report = run(Squares(), stream, tmp_path, "s", str(labelled["v0"]), workers=2)
    dataset, key = label_dataset(str(labelled["v1"]))
    done = score_set(report.channels_file.parent, Labels(dataset), key, label_source(dataset), workers=2)
    out = pq.read_table(done.file)
    assert (done.tiles, done.scored) == (3, 2) and out["tile_id"].to_pylist() == [f"OAM-{X}-{Y}-19", f"OAM-{X + 2}-{Y}-19"] and set(out["split"].to_pylist()) == {"train"}
    assert out["buildings_labeled"].to_pylist() == [3, 2] and out["buildings_found"].to_pylist() == [3, 2]
    assert out["polymetrics"][1].as_py()["fp"] == 1  # the middle square is found but no longer labelled
    assert (tmp_path / "metrics" / "s" / "v0.parquet").exists() is False  # a version is only scored when asked


def test_the_manifest_lists_the_metrics_of_a_prediction_by_dataset_version(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    assert add_metrics(path, "a", "v1", {"file": "x"}) is False
    path.write_text(json.dumps({"predictions": {"a": {"label": "A"}}}))
    assert add_metrics(path, "b", "v1", {}) is False
    assert add_metrics(path, "a", "v0", {"file": "metrics/a/v0.parquet"}) and add_metrics(path, "a", "v1", {"file": "metrics/a/v1.parquet"})
    assert json.loads(path.read_text())["predictions"]["a"]["metrics"] == {"v0": {"file": "metrics/a/v0.parquet"}, "v1": {"file": "metrics/a/v1.parquet"}}
