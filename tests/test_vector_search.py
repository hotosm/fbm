"""The patch index on a small synthetic index: a planted direction must be found, and neighbouring hits merged."""

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.layout import Piece
from vector_search.constants import DIM, GRID
from vector_search.group import group
from vector_search.index import PER, PatchId, PatchIndex, key_of


@pytest.fixture
def index(tmp_path: Path) -> PatchIndex:
    rng = np.random.default_rng(0)
    tiles = np.array([[10, 100 + i, 200] for i in range(40)], np.int32)
    v = rng.normal(size=(len(tiles), PER, DIM)).astype(np.float32)
    # plant a "concept": patches (5..6, 7..8) of tile 3 and (20, 20) of tile 9 share a direction
    d = rng.normal(size=DIM).astype(np.float32)
    d /= np.linalg.norm(d)
    planted = [(3, 5, 7), (3, 5, 8), (3, 6, 7), (3, 6, 8), (9, 20, 20)]
    for t, r, c in planted:
        v[t, r * GRID + c] += 30 * d
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    np.save(tmp_path / "tiles.npy", tiles)
    (tmp_path / "meta.json").write_text(json.dumps({"tiles": len(tiles), "grid": GRID, "dim": DIM}))
    mm = np.memmap(tmp_path / "patches.f16", np.float16, "w+", shape=v.shape)
    mm[:] = v
    mm.flush()
    ix = PatchIndex(tmp_path, device="cpu")
    ix.build_coarse(sample=20000, dim=DIM)  # random data has no low-dimensional structure, so nothing may be dropped here
    return ix


def test_ids_round_trip(index: PatchIndex) -> None:
    p = PatchId(10, 103, 200, 6, 8)
    assert index.patch(index.row(p)) == p
    with pytest.raises(KeyError):
        index.row(PatchId(10, 999, 200, 0, 0))


def test_search_finds_the_planted_patches(index: PatchIndex) -> None:
    pos = np.array([index.row(PatchId(10, 103, 200, 5, 7)), index.row(PatchId(10, 109, 200, 20, 20))])
    w, b = index.fit(pos, np.array([], np.int64))
    rows, logits = index.top(w, b, k=50, exclude=pos)
    assert np.all(np.diff(logits) <= 1e-6)
    found = {(index.patch(r).x - 100, index.patch(r).row, index.patch(r).col) for r in rows[:6]}
    assert {(3, 5, 8), (3, 6, 7), (3, 6, 8)} <= found


def test_negatives_push_a_patch_down(index: PatchIndex) -> None:
    pos = np.array([index.row(PatchId(10, 103, 200, 5, 7))])
    neg = np.array([index.row(PatchId(10, 109, 200, 20, 20))])
    w, b = index.fit(pos, neg)
    assert index.vecs(neg) @ w + b < index.vecs(pos) @ w + b


def test_group_merges_touching_patches() -> None:
    rows = np.array(
        [3 * PER + 5 * GRID + 7, 3 * PER + 5 * GRID + 8, 3 * PER + 6 * GRID + 8, 3 * PER + 20 * GRID + 20, 9 * PER + 5 * GRID + 7]
    )
    gs = group(rows, np.array([2.0, 1.0, 3.0, 0.5, 4.0]))
    assert [(g.tile, len(g.cells)) for g in gs] == [(9, 1), (3, 3), (3, 1)]
    assert gs[1].best == (6, 8) and gs[1].score == 3.0
    assert gs[1].logits == [3.0, 2.0, 1.0]  # best first, like the cells


def test_key_order_matches_tuple_order() -> None:
    keys = [(1, 5, 9), (1, 6, 0), (2, 0, 0)]
    assert list(key_of(*np.array(keys).T)) == sorted(key_of(*np.array(keys).T))


def test_api(index: PatchIndex) -> None:
    from fastapi.testclient import TestClient

    from vector_search.server import create_app

    app = create_app(index, ["https://hot-map.example.org"])
    c = TestClient(app)
    assert c.get("/api/meta").json()["tiles"] == 40
    body = {
        "positives": [{"project": 10, "x": 103, "y": 200, "row": 5, "col": 7}, {"project": 10, "x": 109, "y": 200, "row": 20, "col": 20}],
        "k": 5,
    }
    r = c.post("/api/search", json=body).json()
    assert r["groups"][0]["project"] == 10 and {"x", "y", "cells", "best", "score"} <= set(r["groups"][0])
    assert all(len(g["cell_scores"]) == len(g["cells"]) for g in r["groups"])
    assert all(g["x"] != 103 for g in r["groups"])  # the object around a marked patch is not offered back
    r = c.post("/api/search", json={**body, "hide_neighbours": False}).json()
    assert any(g["x"] == 103 for g in r["groups"])
    assert c.post("/api/search", json={"positives": []}).status_code == 400
    assert c.post("/api/search", json={"positives": [{"project": 10, "x": 1, "y": 1, "row": 0, "col": 0}]}).status_code == 404
    pre = c.options(
        "/api/search",
        headers={
            "Origin": "https://hot-map.example.org",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert pre.headers["access-control-allow-origin"] == "https://hot-map.example.org"


def test_a_group_next_to_a_marked_patch_is_hidden(index: PatchIndex) -> None:
    from vector_search.server import near_marked

    gs = group(np.array([3 * PER + 5 * GRID + 7, 3 * PER + 5 * GRID + 8, 9 * PER + 20 * GRID + 20]), np.array([2.0, 1.0, 0.5]))
    marked = {(3, 6, 9)}  # two patches from the planted object in tile 3
    assert [near_marked(g, marked) for g in gs] == [True, False]
    assert not near_marked(gs[0], {(3, 12, 12)})


def _label_piece(osm_id: int, x: int, y: int, px: tuple[float, float, float, float]) -> Piece:
    """A label as stored: WKB in lon/lat, from a rectangle (left, top, right, bottom) in the pixels of tile (x, y)."""
    import shapely

    from predictions.geo import lonlat

    l, t, r, b = px
    ring = lonlat(np.array([[l, t], [r, t], [r, b], [l, b], [l, t]], float), x, y, 256)
    return {"osm_id": osm_id, "geometry": shapely.to_wkb(shapely.Polygon(ring)), "is_clipped": False}


def test_labels_are_rasterised_per_patch() -> None:
    from vector_search.labels import draw, patch_labels

    # building 7 covers patches (2,3) and (2,4) fully (pixels 24..40 x 16..24) and half of (3,3); building 9 sits inside patch (10,10)
    pieces = [_label_piece(7, 5, 6, (24, 16, 40, 28)), _label_piece(9, 5, 6, (80, 80, 84, 84))]
    image, ids = draw(pieces, 5, 6)
    assert ids == [7, 9]
    osm, cover, any_cover = patch_labels(image, ids)
    def at(r: int, c: int) -> int:
        return r * GRID + c

    assert osm[at(2, 3)] == 7 and cover[at(2, 3)] == 255 and cover[at(2, 4)] == 255
    assert osm[at(3, 3)] == 7 and 100 < cover[at(3, 3)] < 160  # half of it (4 of 8 rows)
    assert osm[at(10, 10)] == 9 and 50 < cover[at(10, 10)] < 110  # a 4 x 4 building in an 8 x 8 patch (edge pixels count)
    assert osm[at(0, 0)] == 0 and cover[at(0, 0)] == 0 and any_cover[at(0, 0)] == 0


def test_a_patch_only_partly_under_a_label_is_neither_labelled_nor_unlabelled(index: PatchIndex) -> None:
    cover = np.zeros(index.T * PER, np.uint8)
    cover[:4] = [0, 4, 100, 200]  # nothing, a pixel's worth, a third, most of it
    cover.tofile(index.dir / "label_any.u8")
    np.zeros(index.T * PER, np.int64).tofile(index.dir / "label_id.i64")
    cover.tofile(index.dir / "label_cover.u8")
    index.load_labels()
    assert index.labeled is not None and index.unlabeled is not None
    assert index.labeled[:4].numpy().tolist() == [False, False, False, True]
    assert index.unlabeled[:4].numpy().tolist() == [True, False, False, False]


def test_search_among_labelled_patches_only(index: PatchIndex) -> None:
    from fastapi.testclient import TestClient

    from vector_search.server import create_app

    # the planted patches of tile 3 are under a label, the one of tile 9 is not
    labelled = np.zeros(index.T * PER, np.uint8)
    for t, r, c in [(3, 5, 7), (3, 5, 8), (3, 6, 7), (3, 6, 8)]:
        labelled[t * PER + r * GRID + c] = 255
    labelled.tofile(index.dir / "label_any.u8")
    ids = np.zeros(index.T * PER, np.int64)
    ids[labelled > 0] = 4242
    ids.tofile(index.dir / "label_id.i64")
    labelled.tofile(index.dir / "label_cover.u8")
    index.load_labels()
    c = TestClient(create_app(index, ["*"]))
    body = {"positives": [{"project": 10, "x": 109, "y": 200, "row": 20, "col": 20}], "k": 10, "hide_neighbours": False}
    everywhere = c.post("/api/search", json=body).json()["groups"]
    only = c.post("/api/search", json={**body, "labels": "labeled"}).json()["groups"]
    none = c.post("/api/search", json={**body, "labels": "unlabeled"}).json()["groups"]
    assert any(g["x"] == 103 for g in everywhere)
    assert [g["x"] for g in only] == [103]  # every result is under a label, and the group is the planted object of tile 3
    assert only[0]["osm_id"] == 4242 and only[0]["label_cover"] == 1.0
    assert none and all(g["x"] != 103 and g["osm_id"] == 0 for g in none)  # nothing under a label
    assert c.get("/api/meta").json()["labels"] is True


@pytest.mark.parametrize("masked", [False, True])
def test_the_cut_off_selection_on_the_cpu_equals_a_full_top_k(index: PatchIndex, masked: bool) -> None:
    import torch

    g = torch.Generator().manual_seed(1)
    scores = torch.randn(2_000_000, generator=g)
    keep = torch.rand(2_000_000, generator=g) < 0.3 if masked else None
    got = index.best_on_cpu(scores, keep, 500)
    assert got is not None
    full = scores if keep is None else scores.masked_fill(~keep, -1e4)
    assert set(got.numpy().tolist()) == set(torch.topk(full, 500).indices.numpy().tolist())
