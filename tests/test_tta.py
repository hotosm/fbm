import numpy as np
import pytest
from numpy.typing import NDArray

from predictions import tta
from predictions.model import Instances, Prediction, PredictionModel, Work


class Gradient(PredictionModel):
    """A model that is exactly equivariant: the brightness, and the unit vector up its slope as (v + 1) / 2."""

    key, channels, vector_work = "gradient", ("mask",), (1, 2)

    def __init__(self, dtype: type[np.float32] | type[np.uint8] = np.float32):
        self.dtype = dtype
        self.seen: list[NDArray[np.uint8]] = []

    def load(self, device: str | None = None) -> None: ...

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        self.seen.append(tiles.copy())
        g = tiles.mean(-1).astype(np.float32) / np.float32(255)
        dy, dx = np.gradient(g, axis=(1, 2))
        n = np.maximum(np.hypot(dx, dy), 1e-6)
        work = np.stack([g, (dx / n + 1) / 2, (dy / n + 1) / 2], 1)
        return Prediction({"mask": g}, np.rint(work * 255).astype(np.uint8) if self.dtype == np.uint8 else work.astype(self.dtype))

    def instances(self, work: Work) -> Instances:
        return Instances(np.zeros(work.shape[1:], np.int32), work[0])

    def provenance(self) -> dict[str, str]:
        return {}


def tiles() -> NDArray[np.uint8]:
    y, x = np.mgrid[:32, :32]
    bump = 255 * np.exp(-((x - 10.0) ** 2 + (y - 20.0) ** 2) / 60)  # one bright spot off the centre: no symmetry to hide a mistake
    return np.repeat(bump[None, ..., None], 3, -1).astype(np.uint8).repeat(2, 0)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_an_equivariant_model_gives_the_same_maps_with_and_without_tta(n: int, dtype: type[np.float32] | type[np.uint8]) -> None:
    plain, averaged = Gradient(dtype).predict(tiles()), tta.predict(Gradient(dtype), tiles(), n)
    assert averaged.work.dtype == plain.work.dtype and averaged.work.shape == plain.work.shape
    np.testing.assert_allclose(averaged.channels["mask"], plain.channels["mask"], atol=1e-6)
    tolerance = 2 if dtype == np.uint8 else 1e-5  # uint8: a level of rounding in each copy
    np.testing.assert_allclose(averaged.work.astype(float), plain.work.astype(float), atol=tolerance)


def test_the_copies_are_turned_and_mirrored_and_one_copy_is_the_plain_prediction() -> None:
    model = Gradient()
    tta.predict(model, tiles(), 8)
    assert len(model.seen) == 8 and len({s.tobytes() for s in model.seen}) == 8
    model = Gradient()
    tta.predict(model, tiles(), 1)
    assert len(model.seen) == 1 and (model.seen[0] == tiles()).all()


def test_without_turning_the_vectors_back_the_average_is_wrong() -> None:
    model = Gradient()
    model.vector_work = None  # treated as plain maps
    plain = Gradient().predict(tiles())
    averaged = tta.predict(model, tiles(), 4)
    assert np.abs(averaged.work[:, 1:] - plain.work[:, 1:]).max() > 0.2


def test_an_unknown_count_is_refused() -> None:
    with pytest.raises(ValueError, match="tta"):
        tta.predict(Gradient(), tiles(), 3)
