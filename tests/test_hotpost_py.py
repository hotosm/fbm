"""hotpost_py (the Python mirror, src/hotpost_py) against hotpost (the Rust, rust/): exact where the Rust is integer or
deterministic float arithmetic (instances, pixel outlines, scores), to float precision where the boolean ops differ (regular outlines:
GEOS here, i_overlay in Rust)."""

import os
from pathlib import Path

import numpy as np
import pytest
import shapely

import hotpost_py
from hotpost_py import python as py

hotpost = pytest.importorskip("hotpost")  # the Rust; without it there is nothing to compare with

# real model maps (the 400 benchmark chips of map-inspector/bench), when they are here; HOT_BENCH_MAPS points at them from a worktree
BENCH = Path(os.environ.get("HOT_BENCH_MAPS", Path(__file__).resolve().parents[1] / "outputs" / "browser_poc" / "data" / "maps" / "torch.npy"))
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)  # pixel coordinates out, so the exact paths can be compared bit for bit


def synthetic_maps(size=128, seed=0) -> np.ndarray:
    """uint8 maps [4, size, size] of a few buildings: boxes (one rotated, one at the tile edge, one with a hole), an L, two touching
    discs, each pixel's vector pointing at its building's centre, with some noise."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    ids = np.zeros((size, size), np.int32)
    ids[10:40, 8:50] = 1
    ids[0:25, 70:100] = 2  # at the edge
    ids[50:90, 10:22] = 3
    ids[78:90, 10:45] = 3  # an L
    ids[55:85, 60:95] = 4
    ids[65:75, 72:83] = 0  # a hole
    rot = (np.abs((xx - 105) * 0.8 + (yy - 105) * 0.6) < 14) & (np.abs(-(xx - 105) * 0.6 + (yy - 105) * 0.8) < 7)
    ids[rot & (ids == 0)] = 5
    for k, (cy, cx) in ((6, (110.0, 30.0)), (7, (110.0, 52.0))):
        ids[(np.hypot(yy - cy, xx - cx) < 11) & (ids == 0)] = k
    interior = (ids > 0).astype(np.float32)
    vx = np.zeros_like(interior)
    vy = np.zeros_like(interior)
    for k in range(1, ids.max() + 1):
        m = ids == k
        cy, cx = yy[m].mean(), xx[m].mean()
        d = np.maximum(np.hypot(cx - xx, cy - yy), 1e-6)
        vx[m], vy[m] = ((cx - xx) / d)[m], ((cy - yy) / d)[m]
    rng = np.random.default_rng(seed)
    maps = np.stack([interior, np.zeros_like(interior), (vx + 1) / 2 * interior, (vy + 1) / 2 * interior])
    maps = np.clip(maps + rng.normal(0, 0.03, maps.shape), 0, 1)
    return np.rint(maps * 255).astype(np.uint8)


def tiles() -> list[np.ndarray]:
    out = [synthetic_maps(seed=s) for s in range(3)]
    if BENCH.exists():
        maps = np.load(BENCH, mmap_mode="r")
        out += [np.ascontiguousarray(maps[i]) for i in range(0, len(maps), 100)]
    return out


TILES = tiles()


def iou(a, b) -> float:
    u = shapely.union(a, b).area
    return shapely.intersection(a, b).area / u if u > 0 else 1.0


def assert_same_found(rs, pyf, exact: bool, w: int | None):
    (ra, fa, aa), (rb, fb, ab) = rs, pyf
    assert fa == fb
    assert [r[0] for r in ra] == [r[0] for r in rb]
    if exact:
        assert aa == ab
    else:
        assert abs(aa - ab) <= 1e-5 * max(aa, 1)
    for (ka, wa, sa, ba), (_, wb, sb, bb) in zip(ra, rb):
        assert sa == sb  # the mean score, summed in the same order
        ga, gb = shapely.from_wkb(wa), shapely.from_wkb(wb)
        assert gb.is_valid
        if exact:
            assert wa == wb, ka
            assert ba == bb
        else:
            assert iou(ga, gb) > 0.999, ka
            if w is not None:  # pixel coordinates
                # the Rust's make_valid (i_overlay) moves a vertex on the tile edge by ~1e-7 px, which its border test (<= 0, >= w)
                # then misses: there the Python says True (the intended result) and the Rust False
                x0, y0, x1, y1 = ga.bounds
                assert ba == bb or (bb and not ba and min(abs(x0), abs(y0), abs(x1 - w), abs(y1 - w)) < 1e-6)


@pytest.mark.parametrize("maps", TILES, ids=lambda m: f"{m.shape[-1]}px")
def test_instance_map_is_bit_exact(maps):
    for flow in ({}, {"footprint_interior": 0.83, "flow_steps": 130}):
        assert np.array_equal(py.instance_map(maps, flow), hotpost.instance_map(maps, flow))


@pytest.mark.parametrize("maps", TILES, ids=lambda m: f"{m.shape[-1]}px")
@pytest.mark.parametrize("simplify_px", [0.0, 1.0])
def test_pixel_outlines_are_bit_exact(maps, simplify_px):
    args = (maps, IDENTITY, {}, None, simplify_px)
    assert_same_found(hotpost.vectorise_maps_affine(*args), py.vectorise_maps_affine(*args), exact=True, w=maps.shape[-1])


@pytest.mark.parametrize("maps", TILES, ids=lambda m: f"{m.shape[-1]}px")
def test_regular_outlines_agree(maps):
    labels = hotpost.instance_map(maps, {})
    reg = hotpost.regular_defaults()
    rs, pys = dict(hotpost.outlines(labels, reg)), dict(py.outlines(labels, reg))
    assert list(rs) == list(pys)  # the same buildings, in the same order (round huts first, then larger first)
    for k in rs:
        assert iou(shapely.from_wkb(rs[k]), shapely.from_wkb(pys[k])) > 0.999, k
    args = (maps, IDENTITY, {}, reg)
    assert_same_found(hotpost.vectorise_maps_affine(*args), py.vectorise_maps_affine(*args), exact=False, w=maps.shape[-1])


def test_lonlat_agrees():
    maps = TILES[0]
    for reg in (None, hotpost.regular_defaults()):
        args = (maps, 280000, 230000, 19, {}, reg)
        (ra, fa, _), (rb, fb, _) = hotpost.vectorise_maps(*args), py.vectorise_maps(*args)
        assert fa == fb and [r[0] for r in ra] == [r[0] for r in rb]
        for a, b in zip(ra, rb):
            ga, gb = shapely.from_wkb(a[1]), shapely.from_wkb(b[1])
            assert gb.is_valid and iou(ga, gb) > 0.999
            if reg is None:  # the same vertices; numpy's and Rust's sinh/atan may differ in the last bit
                assert np.allclose(shapely.get_coordinates(ga), shapely.get_coordinates(gb), rtol=0, atol=1e-12)


def test_vectorise_takes_python_instances():
    maps = TILES[0]
    labels = hotpost.instance_map(maps, {})
    score = maps[0].astype(np.float32) / 255
    for reg in (None, hotpost.regular_defaults()):
        args = (labels, score, 280000, 230000, 19, reg, 1.0)
        rs, pys = hotpost.vectorise(*args), py.vectorise(*args)
        assert_same_found(rs, pys, exact=False, w=None)
        if reg is None:
            assert [r[3] for r in rs[0]] == [r[3] for r in pys[0]]


def test_the_api_is_the_same():
    assert py.regular_defaults() == hotpost.regular_defaults()
    for name in ("vectorise_maps", "vectorise_maps_affine", "vectorise", "instance_map", "outlines", "regular_defaults"):  # hotpost.pyi
        assert callable(getattr(hotpost, name)) and callable(getattr(py, name))
    with pytest.raises(ValueError, match="square"):
        py.instance_map(np.zeros((4, 8, 9), np.uint8), {})
    empty = np.zeros((4, 32, 32), np.uint8)
    assert py.vectorise_maps(empty, 0, 0, 19, {}, None) == hotpost.vectorise_maps(empty, 0, 0, 19, {}, None) == ([], 0, 0.0)


def test_hot_postprocess_python_forces_the_mirror(monkeypatch):
    monkeypatch.setenv("HOT_POSTPROCESS", "python")
    assert hotpost_py._load() == (py, "python")
    monkeypatch.setenv("HOT_POSTPROCESS", "")
    assert hotpost_py._load() == (hotpost, "rust")
