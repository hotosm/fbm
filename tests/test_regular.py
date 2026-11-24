import numpy as np
from numpy.typing import NDArray
from rasterio.features import shapes

from predictions.regular import outer_ring


def traced(me: NDArray[np.bool_]) -> list[list[list[tuple[float, float]]]]:
    """The rings of each piece as `rasterio.features.shapes` traces them, which `outer_ring` stands in for."""
    return [
        [[(float(x), float(y)) for x, y in ring] for ring in g["coordinates"]]
        for g, _ in shapes(me.view(np.uint8), mask=me, connectivity=4)
    ]


def masks() -> list[NDArray[np.bool_]]:
    """Random masks: noise (many diagonal touches), and boxes with bites and holes."""
    rng = np.random.default_rng(0)
    out: list[NDArray[np.bool_]] = []
    for _ in range(3000):
        n = int(rng.integers(3, 24))
        if rng.random() < 0.5:
            m = rng.random((n, n)) < rng.uniform(0.3, 0.95)
        else:
            m = np.zeros((n, n), bool)
            m[1:-1, 1:-1] = True
            for _ in range(int(rng.integers(1, 6))):
                y, x = rng.integers(0, n, 2)
                m[y : y + int(rng.integers(1, 4)), x : x + int(rng.integers(1, 4))] = rng.random() < 0.3
        if m.any():
            out.append(m)
    return out


def test_outer_ring_is_the_outline_that_shapes_traces() -> None:
    ringed = 0
    for m in masks():
        ring = outer_ring(m)
        if ring is not None:
            assert traced(m) == [[[(float(x), float(y)) for x, y in ring]]]
            ringed += 1
    assert ringed > 500


def test_outer_ring_leaves_holes_diagonal_touches_and_several_pieces_to_shapes() -> None:
    hole = np.ones((5, 5), bool)
    hole[2, 2] = False
    touch = np.zeros((4, 4), bool)
    touch[:2, :2] = touch[2:, 2:] = True
    two = np.zeros((3, 5), bool)
    two[:, 0] = two[:, 4] = True
    for m in (hole, touch, two):
        assert outer_ring(m) is None and len(traced(m)) >= 1
    assert outer_ring(np.ones((1, 1), bool)) is not None
