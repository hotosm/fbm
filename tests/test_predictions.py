import importlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage
from shapely import wkb as shapely_wkb
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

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
from predictions.encoders import Json, encoder_of, output_text
from predictions.format import CELL, CHANNELS, LEVELS, SIZE, pack, to_levels, unpack
from predictions.geo import lonlat, vectorise
from predictions.manifest import DatasetEntry, add_prediction
from predictions.model import REGISTRY, Instances, Maps, Prediction, PredictionModel
from predictions.models import by_dataset
from predictions.models._common import Weights
from predictions.models.by_dataset import ByDataset, encoder_file
from predictions.repolygon import polygons_again
from predictions.run import run
from predictions.score import TILE_COUNTS, Benchmark, Labels, load_benchmark, polis, score_set
from predictions import strided
from predictions.strided import STRIDE, StridedStream, corners, fill, kernel
from predictions.tiles import TileStream
from predictions.verify import verify
from predictions.watersheds import WATERSHEDS, kind_of
from training.hot_worker.config import ENCODER, ENCODERS, STAGE_DIMS
from training.hot_worker.model import FINETUNED, OUTPUT, OUTPUTS

importlib.import_module("predictions.models")  # registers the models

X, Y = 361313, 199746


def test_levels_round_to_the_nearest_and_stay_in_range() -> None:
    p = np.array([-0.2, 0.0, 0.07, 0.5, 1.0, 1.4], np.float32)
    assert to_levels(p).tolist() == [0, 0, 1, 8, 15, 15]


def test_a_packed_cell_has_the_size_the_viewer_expects_and_decodes_with_the_viewers_algorithm() -> None:
    levels = np.random.default_rng(0).integers(0, LEVELS, (3, SIZE * SIZE), dtype=np.uint8)
    cells = pack(levels)
    assert cells.shape == (3, CELL) and CELL == 32768

    def viewer_unpack(b: bytes, bits: int = 4) -> NDArray[np.uint8]:  # port of hot-map/map-inspector/src/core/quant.ts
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
    channels = ("mask", "boundary")

    def load(self, device: str | None = None) -> None:
        pass

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        mask = tiles.mean(axis=3, dtype=np.float32) / np.float32(255)
        return Prediction({"mask": mask, "boundary": 1 - mask})

    def instances(self, maps: Maps) -> Instances:
        labels, _ = ndimage.label(maps[0] > 0.5, np.ones((3, 3)))  # eight neighbours
        return Instances(labels, maps[0])

    def provenance(self) -> dict[str, str]:
        return {
            "repo": "test/squares",
            "revision": "abc",
            "description": "squares",
            "postprocess": json.dumps({"watershed": "squares", "thresholds": {"threshold": 127.0}}),
            "score": "mean brightness",
        }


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
        by_split["validation" if i % 3 == 2 else "train"].append(
            {"project_id": project, "tile_x": x, "tile_y": y, "image": squares_jpeg(i), "labels": to_pieces([], x, y)}
        )
    out = tmp_path / "v0"
    write_version({s: build_table(r) for s, r in by_split.items()}, projects, out, version=0, label="v0 test", repo="x/y")
    return out


def test_a_run_writes_both_files_in_output_order_and_reads_back_clean(dataset_folder: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    stream = StridedStream(open_dataset(str(dataset_folder)), Squares())
    report = run(Squares(), stream, out, "squares", str(dataset_folder), batch=3, workers=2)
    assert report.tiles == 7 and report.polygons == 21 and report.tiles_with_polygons == 7  # three squares on every tile
    assert verify(report.channels_file.parent, stream, Squares()) == []
    channels, polygons = pq.read_table(report.channels_file), pq.read_table(report.polygons_file)
    keys = list(zip(channels["project_id"].to_pylist(), channels["tile_id"].to_pylist(), strict=True))
    assert keys == [
        (100, f"OAM-{X}-{Y}-19"),
        (100, f"OAM-{X}-{Y + 1}-19"),
        (100, f"OAM-{X + 1}-{Y}-19"),
        (100, f"OAM-{X + 2}-{Y + 2}-19"),
        (101, f"OAM-{X + 2}-{Y}-19"),
        (101, f"OAM-{X + 3}-{Y}-19"),
        (101, f"OAM-{X + 3}-{Y + 1}-19"),
    ]
    assert (
        set(channels["split"].to_pylist()) == {"train", "validation"} and polygons["tile_id"].to_pylist() == channels["tile_id"].to_pylist()
    )
    cell = channels["mask"][0].as_py()
    levels = unpack(cell).reshape(SIZE, SIZE)
    assert levels[40, 40] == LEVELS - 1 and levels[5, 5] == 0  # white square, black background
    raw_meta = pq.read_schema(report.channels_file).metadata
    assert raw_meta is not None
    meta = {k.decode(): v.decode() for k, v in raw_meta.items()}
    assert (meta["size"], meta["levels"], meta["channels"]) == ("256", "16", "mask,boundary")
    assert (
        sum(i["is_clipped"] for tile in polygons["instances"].to_pylist() for i in tile) == 7
    )  # one square on every tile touches the border
    assert (
        pq.read_metadata(report.channels_file).num_row_groups == 1
        and pq.read_metadata(report.polygons_file).row_group(0).column(0).has_offset_index
    )


def test_a_sample_is_spread_over_the_dataset_and_a_second_run_reuses_finished_parts(dataset_folder: Path, tmp_path: Path) -> None:
    stream = StridedStream(open_dataset(str(dataset_folder)), Squares(), sample=3)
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
    assert manifest["predictions"]["p"] == {
        "label": "P",
        "model": "m",
        "dataset": "v0",
        "channels": ["mask", "boundary"],
        "file": "predictions/p/channels.parquet",
        "polygons": "predictions/p/polygons.parquet",
    }
    assert manifest["models"]["m"] == {"repo": "test/squares", "revision": "abc", "trained_on": "v0"}
    with pytest.raises(SystemExit, match="exists"):
        add_prediction(
            path, dataset_key="v0", dataset=dataset, model_id="m2", model=Squares(), trained_on="v0", prediction_id="p", label="again"
        )
    with pytest.raises(SystemExit, match="not in `datasets`"):
        add_prediction(
            path, dataset_key="v0", dataset=dataset, model_id="m3", model=Squares(), trained_on="elsewhere", prediction_id="q", label="Q"
        )


def test_every_registered_model_declares_valid_channels_and_a_grid() -> None:
    assert {"by-dataset", "unet"} <= set(REGISTRY)
    for cls in REGISTRY.values():
        assert cls.grid >= SIZE and cls.simplify_px >= 0
        for channels in [w.channels for w in WATERSHEDS.values()] if cls is ByDataset else [cls.channels]:  # a by-dataset model stores what its watershed's decoder predicts
            assert channels and set(channels) <= set(CHANNELS)


def test_a_watershed_stores_every_map_of_its_decoder_and_a_vector_as_two_channels() -> None:
    for watershed in WATERSHEDS.values():
        assert len(watershed.channels) == len(watershed.pooling) == watershed.outputs and len(set(watershed.channels)) == watershed.outputs
    assert WATERSHEDS["vector"].vector == ("vector_x", "vector_y") and WATERSHEDS["contact"].vector is None
    maps = np.random.default_rng(0).random((2, 4, 512, 512)).astype(np.float32)
    vector = WATERSHEDS["vector"].from_pairs([])
    stored = vector.stored(maps)
    assert stored.shape == (2, 4, SIZE, SIZE) and np.allclose(stored[:, 0], maps[:, 0].reshape(2, SIZE, 2, SIZE, 2).mean(axis=(2, 4)), atol=1e-6)
    assert np.allclose(stored[:, 1], maps[:, 1].reshape(2, SIZE, 2, SIZE, 2).max(axis=(2, 4)))  # thin lines keep their peak
    decoded = vector.decoded(stored[0], 2 * SIZE)
    assert decoded.dtype == np.uint8 and decoded.shape == (4, 2 * SIZE, 2 * SIZE)


def test_the_weights_of_a_trained_convnext_are_next_to_the_decoders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local = Weights(tmp_path / "dinov3_decoder_best.pt", "unpublished", "local")
    assert encoder_file(local) == tmp_path / "dinov3_encoder_best.pt"  # in the folder of a run
    asked: list[tuple[str, str, str | None]] = []

    def download(repo: str, name: str, revision: str | None = None) -> str:
        asked.append((repo, name, revision))
        return str(tmp_path / name)

    monkeypatch.setattr(by_dataset, "hf_hub_download", download)
    hub = Weights(tmp_path / "snapshot" / "v1.1-c" / "decoder.pt", "LundAISociety/hot-models", "abc123", "v1.1-c")
    assert encoder_file(hub) == tmp_path / "v1.1-c/encoder.pt" and asked == [("LundAISociety/hot-models", "v1.1-c/encoder.pt", "abc123")]  # the commit of the decoder


def test_the_card_the_training_writes_names_both_encoders_and_the_watershed_without_the_perimeter() -> None:
    card: dict[str, Json] = {"encoder": ENCODER, "output": OUTPUT, "finetuned_encoder": FINETUNED}  # what the worker writes into config.json
    assert kind_of(output_text(card)) == "interior-vector" and WATERSHEDS["interior-vector"].outputs == OUTPUTS
    assert kind_of("") == "vector" and kind_of("3 channels at 512 px: interior seeds, building perimeter, contact dams (sigmoid)") == "contact"
    spec = encoder_of(card)
    assert spec.pair is not None and tuple(e.repo for e in spec.pair) == ENCODERS
    assert spec.dim == STAGE_DIMS[0]  # the first map the decoder takes, which ByDataset checks against the weights


def test_a_vector_model_finds_its_buildings_on_its_own_maps_and_takes_its_settings_as_they_are(tmp_path: Path) -> None:
    def model(img_size: int) -> ByDataset:
        folder = tmp_path / str(img_size)
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"img_size": img_size, "surround": 32, "encoder": ENCODER, "output": OUTPUT, "finetuned_encoder": FINETUNED}))
        (folder / "postprocess.json").write_text(json.dumps({"settings_used": {"FLOW_STEPS": 109, "FLOW_MIN_PX": 2, "MIN_INSTANCE_AREA": 6}}))
        return ByDataset(Weights(folder / "decoder.pt", "unpublished", "local"))

    small, large = model(256), model(512)
    assert (small.grid, large.grid) == (256, 512)  # not enlarged to 512 px first
    assert (small.watershed.settings()["flow_steps"], small.watershed.settings()["flow_min_px"]) == (109, 2)  # in px of its own maps, as the sweep gives them
    assert (small.simplify_px, large.simplify_px) == (0.5, 1.0)  # the same distance on the ground
    assert (small.surround, large.surround) == (32, 32)  # the card says how much of the map around the tile the network takes


def test_a_model_with_surroundings_gets_the_map_around_each_tile_and_merges_the_windows_of_its_neighbours(dataset_folder: Path) -> None:
    class Around(Squares):
        surround = 32

        def __init__(self) -> None:
            self.seen: list[NDArray[np.uint8]] = []

        def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
            self.seen.append(tiles)
            return super().predict(tiles)  # maps for the whole window, the surroundings too

    model = Around()
    stream = StridedStream(open_dataset(str(dataset_folder)), model)
    maps: dict[tuple[int, int, int], NDArray[np.float32]] = {}
    for batch in stream.batches(stream.parts(), 8):
        assert batch.prediction is not None
        for i, row in enumerate(stream.order[batch.rows]):
            maps[(int(stream.project[row]), int(stream.x[row]), int(stream.y[row]))] = batch.prediction.channels["mask"][i]
    windows = np.concatenate(model.seen)
    assert windows.shape == (7, SIZE + 64, SIZE + 64, 3)  # a window for each of the seven tiles, none twice
    first, right = stream.decode(squares_jpeg(1)), stream.decode(squares_jpeg(3))  # tile (X, Y) of project 100 and the one to its right
    found = [w for w in windows if np.array_equal(w[32:-32, 32:-32], first)]
    assert len(found) == 1
    assert np.array_equal(found[0][32:-32, -32:], right[:, :32]) and right[:, :32].any()  # the first columns of the right tile, which are not black
    assert not found[0][:32].any() and not found[0][:, :32].any()  # nothing above or to the left: black, not copied from the tile
    blended = maps[(100, X, Y)]  # the tile and MARGIN px around it
    assert blended.shape == (SIZE + 2 * strided.MARGIN,) * 2
    margin = strided.MARGIN
    np.testing.assert_allclose(blended[margin:-margin, margin:-margin], first.mean(axis=2) / 255, atol=1e-4)
    np.testing.assert_allclose(blended[margin:-margin, -margin:], right[:, :margin].mean(axis=2) / 255, atol=1e-4)  # from the neighbour's window, which has the same picture there
    assert not blended[:margin].any() and not blended[:, :margin].any()  # no tile there: nothing to merge


# ---------------------------------------------------------------- scores


def square_buildings(shift: int, x: int, y: int) -> list[Building]:
    """The white squares of `squares_jpeg(shift)` as labels."""
    boxes = [(20, 60, 20 + shift, 60 + shift), (100, 140, 150, 200), (200, 256, 0, 40)]  # rows, columns
    return [
        Building(i, Polygon(lonlat(np.array([(c0, r0), (c1, r0), (c1, r1), (c0, r1)]), x, y, SIZE)))
        for i, (r0, r1, c0, c1) in enumerate(boxes)
    ]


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


def make_benchmark(root: Path, keys: list[tuple[int, int, int]]) -> Benchmark:
    """A benchmark `b` in a metrics repo at `root` with these tiles (project, x, y), all in split `train`, each counting 1."""
    folder = root / "benchmarks" / "b"
    folder.mkdir(parents=True)
    meta = {
        "format": 1,
        "id": "b",
        "name": "B",
        "description": "d",
        "dataset": {"repo": "x/y", "revision": "v0"},
        "slice_by": [{"attribute": "split", "label": "Split"}],
        "resample": "project",
    }
    (folder / "benchmark.json").write_text(json.dumps(meta))
    table = {
        "project_id": pa.array([k[0] for k in keys], pa.int32()),
        "tile_id": [f"OAM-{k[1]}-{k[2]}-19" for k in keys],
        "tile_x": pa.array([k[1] for k in keys], pa.int32()),
        "tile_y": pa.array([k[2] for k in keys], pa.int32()),
        "weight": pa.array([1.0] * len(keys), pa.float32()),
        "split": ["train"] * len(keys),
    }
    pq.write_table(pa.table(table), folder / "tiles.parquet")
    return load_benchmark(folder)


def test_a_set_is_scored_into_the_tile_scores_of_its_model_and_the_set_is_left_alone(labelled: dict[str, Path], tmp_path: Path) -> None:
    stream = StridedStream(open_dataset(str(labelled["v0"])), Squares())
    report = run(Squares(), stream, tmp_path, "s", str(labelled["v0"]), workers=2)
    before = report.channels_file.read_bytes()
    benchmark = make_benchmark(tmp_path / "metrics", [(100, X + i, Y) for i in range(3)])
    done = score_set(report.channels_file.parent, Labels(open_dataset(str(labelled["v0"]))), benchmark, "m", workers=2)
    assert (
        done.file == tmp_path / "metrics" / "models" / "m" / "tile_scores" / "b.parquet"
        and done.scored == 3
        and report.channels_file.read_bytes() == before
    )
    out = pq.read_table(done.file)
    assert out.schema.names == ["project_id", "tile_id", *TILE_COUNTS]
    assert out["tile_id"].to_pylist() == pq.read_table(report.channels_file, columns=["tile_id"])["tile_id"].to_pylist()
    assert (out["tp"].to_pylist(), out["fp"].to_pylist(), out["fn"].to_pylist()) == (
        [2, 2, 2],
        [0, 0, 0],
        [0, 0, 0],
    )  # the square at the border is not scored
    tp = out["tp"].to_pylist()
    assert all(i / t > 0.9 for i, t in zip(out["sum_iou"].to_pylist(), tp, strict=True))
    assert all(p / t < 1.0 for p, t in zip(out["sum_polis"].to_pylist(), tp, strict=True))  # a pixel is 0.3 m
    assert min(out["px_tp"].to_pylist()) > 0 and max(out["px_fp"].to_pylist()) < min(out["px_tp"].to_pylist()) * 0.1
    assert done.totals["tp"] == 6 and done.totals["fn"] == 0
    score_set(report.channels_file.parent, Labels(open_dataset(str(labelled["v0"]))), benchmark, "m", workers=2)  # again: replaces the file
    assert pq.read_table(done.file).equals(out)


def test_only_the_tiles_of_the_benchmark_are_scored_and_a_tile_the_labels_lack_is_refused(
    labelled: dict[str, Path], tmp_path: Path
) -> None:
    stream = StridedStream(open_dataset(str(labelled["v0"])), Squares())
    report = run(Squares(), stream, tmp_path, "s", str(labelled["v0"]), workers=2)
    labels = Labels(open_dataset(str(labelled["v1"])))  # v1 does not have the second tile
    benchmark = make_benchmark(tmp_path / "metrics", [(100, X, Y), (100, X + 2, Y)])
    done = score_set(report.channels_file.parent, labels, benchmark, "m", workers=2)
    out = pq.read_table(done.file)
    assert (done.tiles, done.scored) == (3, 2) and out["tile_id"].to_pylist() == [f"OAM-{X}-{Y}-19", f"OAM-{X + 2}-{Y}-19"]
    assert (out["tp"].to_pylist(), out["fp"].to_pylist(), out["fn"].to_pylist()) == (
        [2, 1],
        [0, 1],
        [0, 0],
    )  # the middle square is found but no longer labelled
    with pytest.raises(SystemExit, match="lack a tile"):
        score_set(report.channels_file.parent, labels, make_benchmark(tmp_path / "other", [(100, X + 1, Y)]), "m", workers=2)
    with pytest.raises(SystemExit, match="has 3 of the 4 tiles"):
        score_set(
            report.channels_file.parent,
            Labels(open_dataset(str(labelled["v0"]))),
            make_benchmark(tmp_path / "more", [(100, X + i, Y) for i in range(3)] + [(100, X + 9, Y)]),
            "m",
            workers=2,
        )


def test_a_strided_run_of_a_model_that_looks_at_one_pixel_at_a_time_stores_the_tiles_own_maps(dataset_folder: Path, tmp_path: Path) -> None:
    dataset = open_dataset(str(dataset_folder))
    stream = StridedStream(dataset, Squares())
    report = run(Squares(), stream, tmp_path / "strided", "squares", str(dataset_folder), batch=3, workers=2)
    assert report.tiles == 7 and verify(report.channels_file.parent, stream, Squares()) == []
    table = pq.read_table(report.channels_file)
    images = np.concatenate([b.images for b in TileStream(dataset).batches([(0, 7)], 7)])
    expected = to_levels(Squares().predict(images).channels["mask"]).reshape(7, -1)
    for cell, own in zip(table["mask"].to_pylist(), expected, strict=True):  # tiles with gaps around them are blended from windows with filled pixels, which weigh nothing
        assert np.abs(unpack(cell).astype(int) - own.astype(int)).max() <= 1
    raw_meta = pq.read_schema(report.channels_file).metadata
    assert raw_meta is not None and raw_meta[b"stride"] == str(STRIDE).encode()


def test_the_polygons_made_again_from_the_channels_file_are_the_ones_of_the_run(dataset_folder: Path, tmp_path: Path) -> None:
    stream = StridedStream(open_dataset(str(dataset_folder)), Squares())
    report = run(Squares(), stream, tmp_path, "squares", str(dataset_folder), batch=3, workers=2)
    again = polygons_again(Squares(), report.channels_file, workers=2)
    assert again.equals(pq.read_table(report.polygons_file).select(again.column_names)), "the same tiles, the same buildings, byte for byte"


def test_the_windows_over_a_tile_cover_it_and_start_a_stride_apart() -> None:
    tiles = np.array([[10, 20], [11, 20], [12, 21]], np.int64)
    found = corners(tiles, 11, 20)
    assert len(found) in (4, 6, 9) and all(abs(a[0] - b[0]) in (0, STRIDE, 2 * STRIDE, 3 * STRIDE) for a in found for b in found)
    covered = np.zeros(SIZE, int)
    for cx, _ in {(c[0], 0) for c in found}:
        lo, hi = max(cx - 11 * SIZE, 0), min(cx + SIZE - 11 * SIZE, SIZE)
        covered[lo:hi] += 1
    assert covered.min() >= 1  # every pixel column of the tile is in a window


def test_an_aligned_run_has_one_window_on_each_tile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strided, "ALIGNED", True)
    tiles = np.array([[10, 20], [11, 20], [12, 21]], np.int64)
    assert corners(tiles, 11, 20) == [(11 * SIZE, 20 * SIZE)]


def test_windows_can_be_further_apart_down_than_across(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strided, "STRIDE_Y", 250)
    tiles = np.array([[x, y] for x in range(5) for y in range(5)], np.int64)
    found = {c for x in range(5) for y in range(5) for c in corners(tiles, x, y)}
    assert len({c[0] for c in found}) == 7 and len({c[1] for c in found}) == 6  # 7 x 6 windows for 5 x 5 tiles


def test_a_window_weighs_most_in_the_middle_and_missing_pixels_are_copied_from_the_nearest_ones() -> None:
    weight = kernel()
    assert weight[SIZE // 2, SIZE // 2] == pytest.approx(1, abs=0.01) and weight[0, 0] < 1e-6 and weight[0, SIZE // 2] < 0.001
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    canvas[:, :100] = (10, 20, 30)
    valid = np.zeros((SIZE, SIZE), np.bool_)
    valid[:, :100] = True
    filled = fill(canvas, valid)
    assert (filled[:, 100:] == (10, 20, 30)).all() and (filled[:, :100] == canvas[:, :100]).all()


def test_a_building_across_a_tile_border_is_one_shape_cut_in_two_along_the_border(tmp_path: Path) -> None:
    arr = np.zeros((SIZE, SIZE * 2, 3), np.uint8)
    arr[100:150, 200:310] = 255  # one white building over the border of the two tiles
    left, right = arr[:, :SIZE], arr[:, SIZE:]
    projects: dict[int, ProjectEntry] = {}
    rows: list[TileInput] = []
    for dx, half in enumerate((left, right)):
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(half)).save(buf, format="PNG")
        add_tile_to_project(projects.setdefault(1, project_entry("P", "Nepal", "HOT", "https://t/{z}/{x}/{y}")), X + dx, Y)
        rows.append({"project_id": 1, "tile_x": X + dx, "tile_y": Y, "image": buf.getvalue(), "labels": to_pieces([], X + dx, Y)})
    write_version({"train": build_table(rows)}, projects, tmp_path / "v", version=0, label="v0 test", repo="x/y")
    dataset = open_dataset(str(tmp_path / "v"))
    pieces: dict[str, list[BaseGeometry]] = {}
    for name, stream in (("strided", StridedStream(dataset, Squares())),):
        report = run(Squares(), stream, tmp_path / name, name, str(tmp_path / "v"), batch=2, workers=2)
        table = pq.read_table(report.polygons_file).to_pydict()
        pieces[name] = [shapely_wkb.loads(i["geometry"]) for tile in table["instances"] for i in tile if i["is_clipped"]]
    assert len(pieces["strided"]) == 2  # one piece in each tile
    joined = shapely.union_all(pieces["strided"])
    assert joined.geom_type == "Polygon"  # the two pieces meet: no gap along the border
    assert joined.area == pytest.approx(sum(p.area for p in pieces["strided"]), rel=1e-6)  # and do not overlap
    assert len(shapely.get_coordinates(shapely.simplify(joined, 1e-9))) == 5  # a rectangle
