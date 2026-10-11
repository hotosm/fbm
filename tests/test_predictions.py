import io
import json
from typing import ClassVar

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import shapely
from PIL import Image

from pipeline.layout import add_tile_to_project, build_table, open_dataset, project_entry, to_pieces, write_version
from pipeline.tile import tile_bounds
from predictions import models  # noqa: F401  registers the models
from predictions.format import CELL, LEVELS, SIZE, pack, to_levels, unpack
from predictions.geo import vectorise
from predictions.manifest import add_prediction
from predictions.model import REGISTRY, Instances, Prediction, PredictionModel
from predictions.run import run
from predictions.tiles import TileStream
from predictions.verify import verify

X, Y = 361313, 199746


def test_levels_round_to_the_nearest_and_stay_in_range():
    p = np.array([-0.2, 0.0, 0.017, 0.5, 1.0, 1.4], np.float32)
    assert to_levels(p).tolist() == [0, 0, 1, 16, 31, 31]


def test_a_packed_cell_has_the_size_the_viewer_expects_and_decodes_with_the_viewers_algorithm():
    levels = np.random.default_rng(0).integers(0, LEVELS, (3, SIZE * SIZE), dtype=np.uint8)
    cells = pack(levels)
    assert cells.shape == (3, CELL) and CELL == 40960

    def viewer_unpack(b: bytes, bits: int = 5) -> np.ndarray:  # port of map-inspector/src/core/quant.ts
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


def test_a_label_map_becomes_polygons_in_lon_lat_cut_to_the_tile():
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


class Squares(PredictionModel):
    """Finds the white squares of a tile; for the tests."""

    key = "squares"
    channels: ClassVar[tuple[str, ...]] = ("mask", "boundary")

    def load(self, device=None):
        pass

    def predict(self, tiles):
        mask = tiles.mean(axis=3, dtype=np.float32) / 255
        return Prediction({"mask": mask, "boundary": 1 - mask}, (mask * 255).astype(np.uint8))

    def instances(self, work):
        n, labels = cv2.connectedComponents((work > 127).astype(np.uint8))
        return Instances(labels.astype(np.int32), work.astype(np.float32) / 255)

    def provenance(self):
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
def dataset_folder(tmp_path):
    by_split: dict[str, list] = {"train": [], "validation": []}
    projects = {}
    for i, (project, dx, dy) in enumerate([(101, 3, 1), (100, 0, 0), (101, 2, 0), (100, 1, 0), (100, 0, 1), (101, 3, 0), (100, 2, 2)]):
        x, y = X + dx, Y + dy
        add_tile_to_project(projects.setdefault(project, project_entry(f"P{project}", "Nepal", "HOT", "https://t/{z}/{x}/{y}")), x, y)
        by_split["validation" if i % 3 == 2 else "train"].append({"project_id": project, "tile_x": x, "tile_y": y, "image": squares_jpeg(i), "labels": to_pieces([], x, y)})
    out = tmp_path / "v0"
    write_version({s: build_table(r) for s, r in by_split.items()}, projects, out, version=0, label="v0 test", repo="x/y")
    return out


def test_a_run_writes_both_files_in_output_order_and_reads_back_clean(dataset_folder, tmp_path):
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
    meta = {k.decode(): v.decode() for k, v in pq.read_schema(report.channels_file).metadata.items()}
    assert (meta["size"], meta["levels"], meta["channels"]) == ("256", "32", "mask,boundary")
    assert sum(i["is_clipped"] for tile in polygons["instances"].to_pylist() for i in tile) == 7  # one square on every tile touches the border
    assert pq.read_metadata(report.channels_file).num_row_groups == 1 and pq.read_metadata(report.polygons_file).row_group(0).column(0).has_offset_index


def test_a_sample_is_spread_over_the_dataset_and_a_second_run_reuses_finished_parts(dataset_folder, tmp_path):
    stream = TileStream(open_dataset(str(dataset_folder)), sample=3)
    assert len(stream) == 3 and stream.order[0] == TileStream(open_dataset(str(dataset_folder))).order[0]
    first = run(Squares(), stream, tmp_path, "s", str(dataset_folder), workers=1)
    part = tmp_path / ".work" / "s" / "channels" / "part-0000.parquet"
    stamp = part.stat().st_mtime_ns
    second = run(Squares(), stream, tmp_path, "s", str(dataset_folder), workers=1)
    assert part.stat().st_mtime_ns == stamp and second.tiles == first.tiles  # the part was not computed again


def test_the_manifest_gets_the_entries_and_published_ids_are_never_overwritten(tmp_path):
    path = tmp_path / "manifest.json"
    dataset = {"repo": "x/y", "revision": "v0", "label": "v0", "tiles": 7, "commit": "c"}
    add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m", model=Squares(), trained_on="v0", prediction_id="p", label="P")
    manifest = json.loads(path.read_text())
    assert manifest["predictions"]["p"] == {"label": "P", "model": "m", "dataset": "v0", "channels": ["mask", "boundary"], "file": "predictions/p/channels.parquet", "polygons": "predictions/p/polygons.parquet"}
    assert manifest["models"]["m"] == {"repo": "test/squares", "revision": "abc", "trained_on": "v0"}
    with pytest.raises(SystemExit, match="exists"):
        add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m2", model=Squares(), trained_on="v0", prediction_id="p", label="again")
    with pytest.raises(SystemExit, match="not in `datasets`"):
        add_prediction(path, dataset_key="v0", dataset=dataset, model_id="m3", model=Squares(), trained_on="elsewhere", prediction_id="q", label="Q")


def test_every_registered_model_declares_valid_channels_and_a_grid():
    assert {"by-dataset", "asymmetric", "unet", "hotv5"} <= set(REGISTRY)
    for cls in REGISTRY.values():
        assert cls.channels and set(cls.channels) <= {"mask", "boundary", "contact"} and cls.grid >= SIZE and cls.simplify_px >= 0


def test_the_decoder_has_the_parameters_of_the_trained_models():
    torch = pytest.importorskip("torch")
    del torch
    from predictions.models._dinov3 import Decoder

    assert sum(p.numel() for p in Decoder().parameters()) == 2_253_954  # what the published weights have: a drifting copy of the architecture would not load them
