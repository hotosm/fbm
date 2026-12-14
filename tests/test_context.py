import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from pathlib import Path
from typing import Self

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from cv2.typing import MatLike
from worker_data import StoredLabel, solid, write_tiles

from pipeline.layout import Dataset
from training import context
from training.context import (
    TILE,
    Fetch,
    build,
    cog_of,
    decode,
    fetch_url,
    sharp_image,
    template_of,
    tile_url,
    write_project,
)

COG = "https://example.org/cog.tif"
TEMPLATE = f"https://titiler.example.org/cog/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x.jpeg?url={COG}"

COLORS = {
    (0, 0): (255, 0, 0),
    (1, 0): (0, 255, 0),
    (0, 1): (0, 0, 255),
    (1, 1): (255, 255, 0),
}  # the four z20 tiles of a z19 tile, by (i, j)


def drone_resolution(cog: str) -> float:
    return 0.15


def http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "error", Message(), None)


def read(data: bytes | None) -> MatLike:
    """A JPEG as (H, W, 3) uint8 RGB."""
    assert data is not None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return image[:, :, ::-1]


def fake_fetch(
    requests: list[str] | None = None, missing: frozenset[tuple[int, int, int]] | set[tuple[int, int, int]] = frozenset()
) -> Fetch:
    """A titiler that has a solid tile for each z20 tile: its colour is one of COLORS, by where it is in its z19 tile."""

    def fetch(url: str) -> bytes | None:
        if requests is not None:
            requests.append(url)
        zoom, x, y = (int(v) for v in url.split("/WebMercatorQuad/")[1].split("@")[0].split("/"))
        if (zoom, x, y) in missing:
            return None
        return solid(COLORS[(x % 2, y % 2)], TILE)

    return fetch


def test_a_z19_tile_is_put_together_from_its_four_z20_tiles() -> None:
    requests: list[str] = []
    image = read(sharp_image(TEMPLATE, 10, 20, fake_fetch(requests)))
    assert image.shape == (2 * TILE, 2 * TILE, 3)
    assert sorted(requests) == sorted(tile_url(TEMPLATE, 20, 20 + i, 40 + j) for i in (0, 1) for j in (0, 1))
    for (i, j), color in COLORS.items():  # the tile at (i, j) of the four is in that quarter of the image
        quarter = image[j * TILE : (j + 1) * TILE, i * TILE : (i + 1) * TILE].reshape(-1, 3).mean(0)
        assert np.abs(quarter - color).max() < 12


def test_a_tile_that_titiler_does_not_have_is_black() -> None:
    image = read(sharp_image(TEMPLATE, 10, 20, fake_fetch(missing={(20, 21, 40)})))
    inside = slice(16, TILE - 16)  # away from the edges, where the JPEG rings
    assert (
        image[inside, TILE + 16 : 2 * TILE - 16].max() < 12 and image[inside, inside].max() > 200
    )  # the second tile of the first row is gone
    assert decode(None).shape == (TILE, TILE, 3) and decode(None).max() == 0


def test_something_that_is_not_a_tile_is_refused() -> None:
    with pytest.raises(ValueError, match="256 px"):
        decode(solid((1, 2, 3), 100))


def test_a_tile_server_url_is_filled_in_with_the_south_counted_y() -> None:
    assert tile_url("https://s.example.org/{z}/{x}/{-y}.png", 20, 5, 6) == f"https://s.example.org/20/5/{2**20 - 1 - 6}.png"
    assert tile_url("https://s.example.org/{z}/{x}/{y}.png", 20, 5, 6) == "https://s.example.org/20/5/6.png"


def test_the_tiles_come_from_titiler_for_openaerialmap_imagery_and_from_the_imagery_url_for_a_tile_server() -> None:
    oam = template_of({"imagery_url": "https://tiles.openaerialmap.org/abc/0/def/{z}/{x}/{y}"})
    assert oam is not None and oam.startswith("https://titiler.hotosm.org/cog/tiles/") and "abc/0/def.tif" in oam
    server = "https://geoserver.example.org/tms/1.0.0/Layer@EPSG:900913@png/{z}/{x}/{-y}.png"
    assert template_of({"imagery_url": server}) == server
    assert template_of({"imagery_url": "https://example.org/imagery"}) is None


def test_the_cog_comes_from_the_openaerialmap_url() -> None:
    url = "https://tiles.openaerialmap.org/abc/0/def/{z}/{x}/{y}"
    assert cog_of({"imagery_url": url}) == "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/abc/0/def.tif"
    assert cog_of({"imagery_url": "https://example.org/{z}/{x}/{y}"}) is None


def no_sleep(seconds: float) -> None:
    pass


class Response:
    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status, self.body = status, body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        pass

    def read(self) -> bytes:
        return self.body


def test_a_request_that_fails_is_tried_again_and_a_missing_tile_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context.time, "sleep", no_sleep)
    answers: Iterator[Exception | Response] = iter([urllib.error.URLError("reset"), http_error("u", 503), Response(200, b"ok")])

    def urlopen(request: urllib.request.Request, timeout: float) -> Response:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(context.urllib.request, "urlopen", urlopen)
    assert fetch_url("https://example.org/u") == b"ok"

    def missing(request: urllib.request.Request, timeout: float) -> Response:
        raise http_error(request.full_url, 404)

    monkeypatch.setattr(context.urllib.request, "urlopen", missing)
    assert fetch_url("https://example.org/u") is None

    def no_content(request: urllib.request.Request, timeout: float) -> Response:
        return Response(204)

    monkeypatch.setattr(context.urllib.request, "urlopen", no_content)
    assert fetch_url("https://example.org/u") is None


def test_a_request_that_keeps_failing_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context.time, "sleep", no_sleep)

    def refused(request: urllib.request.Request, timeout: float) -> Response:
        raise http_error(request.full_url, 403)

    monkeypatch.setattr(context.urllib.request, "urlopen", refused)
    with pytest.raises(urllib.error.HTTPError):
        fetch_url("https://example.org/u")


def dataset_with_two_projects(tmp_path: Path) -> Dataset:
    """Project 1 has drone imagery (z21 at 0.075 m/px), project 2 is no sharper than the tiles (0.3 m/px)."""
    from pipeline.layout import open_dataset

    rows: list[tuple[int, int, int, bytes, list[StoredLabel]]] = [
        (1, 10, 20, solid((9, 9, 9)), []),
        (1, 11, 20, solid((9, 9, 9)), []),
        (2, 30, 40, solid((9, 9, 9)), []),
    ]
    write_tiles(tmp_path / "ds", "train", rows)
    manifest = {
        "format": 2,
        "dataset": {"version": 1, "label": "t", "repo": "r", "revision": None, "commit": None, "tiles": 3},
        "projects": {
            "1": {
                "name": "Drone",
                "country": "X",
                "organisation": "o",
                "imagery_url": "https://tiles.openaerialmap.org/a/0/b/{z}/{x}/{y}",
                "tiles": 2,
                "bbox": [0.0, 0.0, 0.001, 0.001],
            },
            "2": {
                "name": "Satellite",
                "country": "X",
                "organisation": "o",
                "imagery_url": "https://tiles.openaerialmap.org/c/0/d/{z}/{x}/{y}",
                "tiles": 1,
                "bbox": [0.0, 0.0, 0.001, 0.001],
            },
        },
        "tile_files": [{"path": "tiles/train-00000.parquet", "split": "train", "rows": 3}],
    }
    (tmp_path / "ds" / "manifest.json").write_text(json.dumps(manifest))
    return open_dataset(str(tmp_path / "ds"))


def test_a_run_writes_one_file_per_project_with_sharper_imagery_and_goes_on_where_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    def native_resolution(cog: str) -> float:
        return 0.15 if cog.endswith("a/0/b.tif") else 0.3  # 0.3 m/px at z19: the second is as sharp as the tile

    monkeypatch.setattr(context, "native_resolution", native_resolution)
    ds = dataset_with_two_projects(tmp_path)
    requests: list[str] = []
    manifest = build(ds, tmp_path / "out", ["train"], 20, 2, None, fake_fetch(requests))
    assert list(manifest["projects"]) == ["1"] and manifest["projects"]["1"]["zoom"] == 20 and manifest["projects"]["1"]["tiles"] == 2
    assert len(requests) == 2 * 4  # four z20 tiles for each of the two tiles of the project, none for the other project
    files = sorted((tmp_path / "out" / "tiles").iterdir())
    assert [f.name for f in files] == ["train-00001.parquet"]
    table = pq.read_table(files[0])
    assert table.column_names == ["project_id", "tile_x", "tile_y", "image"] and table["tile_x"].to_pylist() == [10, 11]
    image = read(table["image"][0].as_py()["bytes"])
    assert image.shape == (2 * TILE, 2 * TILE, 3)

    again: list[str] = []
    build(ds, tmp_path / "out", ["train"], 20, 2, None, fake_fetch(again))
    assert again == []  # finished projects are not fetched again
    assert json.loads((tmp_path / "out" / "manifest.json").read_text())["projects"].keys() == {"1"}


def test_a_tile_that_the_imagery_does_not_reach_at_all_has_no_sharp_image() -> None:
    everything_missing = {(20, 20 + i, 40 + j) for i in (0, 1) for j in (0, 1)}
    assert sharp_image(TEMPLATE, 10, 20, fake_fetch(missing=everything_missing)) is None


def test_the_tiles_without_a_sharp_image_are_left_out_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "train-00001.parquet"
    gone = {(20, 22, 40 + j) for j in (0, 1)} | {(20, 23, 40 + j) for j in (0, 1)}  # the z20 tiles of the z19 tile (11, 20)
    kept = write_project(path, 1, [(10, 20), (11, 20)], TEMPLATE, fake_fetch(missing=gone), workers=2)
    assert kept == 1 and pq.read_table(path)["tile_x"].to_pylist() == [10]


def test_a_request_that_is_refused_for_the_rate_or_stops_short_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context.time, "sleep", no_sleep)
    answers: Iterator[Exception | Response] = iter(
        [
            http_error("u", 429),
            http.client.IncompleteRead(b"par"),
            http_error("u", 408),
            Response(200, b"ok"),
        ]
    )

    def urlopen(request: urllib.request.Request, timeout: float) -> Response:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(context.urllib.request, "urlopen", urlopen)
    assert fetch_url("https://example.org/u") == b"ok"


def test_a_project_that_fails_is_noted_and_the_others_are_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "native_resolution", drone_resolution)  # both projects are drone projects
    ds = dataset_with_two_projects(tmp_path)

    def refuse_the_first_project(url: str) -> bytes | None:
        if "a/0/b.tif" in url:
            raise http_error(url, 403)
        return fake_fetch()(url)

    manifest = build(ds, tmp_path / "out", ["train"], 20, 2, None, refuse_the_first_project)
    assert list(manifest["failed"]) == ["1"] and "403" in manifest["failed"]["1"] and list(manifest["projects"]) == ["2"]
    assert [f.name for f in (tmp_path / "out" / "tiles").iterdir()] == ["train-00002.parquet"]

    manifest = build(ds, tmp_path / "out", ["train"], 20, 2, None, fake_fetch())  # the next run does the project that failed
    assert manifest["failed"] == {} and set(manifest["projects"]) == {"1", "2"}


def test_a_run_for_some_projects_keeps_what_the_manifest_says_of_the_others(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "native_resolution", drone_resolution)
    ds = dataset_with_two_projects(tmp_path)
    build(ds, tmp_path / "out", ["train"], 20, 2, None, fake_fetch())
    manifest = build(ds, tmp_path / "out", ["train"], 20, 2, [2], fake_fetch())
    assert set(manifest["projects"]) == {"1", "2"}
    with pytest.raises(ValueError, match="use another folder"):
        build(ds, tmp_path / "out", ["train"], 21, 2, None, fake_fetch())


def test_the_folder_has_a_card_that_says_what_it_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context, "native_resolution", drone_resolution)
    build(dataset_with_two_projects(tmp_path), tmp_path / "out", ["train"], 20, 2, None, fake_fetch())
    card = (tmp_path / "out" / "README.md").read_text()
    assert card.startswith("---") and "2 projects, 3 tiles" in card and "z20" in card
