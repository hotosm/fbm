import numpy as np
import pytest

from inference.postprocess_vector import DEFAULT, Settings, instance_map


def two_touching_discs(size=96, radius=20):
    """Interior and vectors of two discs that touch: each pixel's vector points at its disc's centre, stored as (v + 1) / 2."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    centres = [(48.0, 28.0), (48.0, 68.0)]
    nearest = np.argmin([np.hypot(yy - cy, xx - cx) for cy, cx in centres], axis=0)
    cy, cx = (np.choose(nearest, [c[0] for c in centres]), np.choose(nearest, [c[1] for c in centres]))
    dist = np.hypot(cy - yy, cx - xx)
    interior = (dist < radius).astype(np.float32)
    unit = np.stack([cx - xx, cy - yy]) / np.maximum(dist, 1e-6)
    return interior, np.zeros_like(interior), ((unit + 1) / 2 * interior).astype(np.float32)


def test_vectors_split_two_touching_buildings():
    interior, boundary, vectors = two_touching_discs()
    instances = instance_map(interior, boundary, vectors)
    assert instances.max() == 2
    assert instances[48, 28] != instances[48, 68] and instances[48, 28] > 0 and instances[48, 68] > 0
    assert (instances[interior == 0] == 0).all()


def test_no_buildings_give_an_empty_map():
    empty = np.zeros((64, 64), np.float32)
    assert not instance_map(empty, empty, np.zeros((2, 64, 64), np.float32)).any()


def test_settings_from_pairs_casts_to_the_type_of_each_setting():
    s = Settings.from_pairs(["FOOTPRINT_INTERIOR=0.38", "flow_min_px=10"])
    assert (s.footprint_interior, s.flow_min_px) == (0.38, 10) and isinstance(s.flow_min_px, int)
    assert s.flow_steps == DEFAULT.flow_steps


def test_settings_from_pairs_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="unknown settings"):
        Settings.from_pairs(["nope=1"])


def test_rust_gives_the_python_instances_on_8_bit_maps():
    from inference import postprocess_vector

    if postprocess_vector.hotpost is None:
        pytest.skip("hotpost (rust/) is not installed")
    interior, boundary, vectors = two_touching_discs()
    rng = np.random.default_rng(0)
    noisy = [np.rint(np.clip(m + rng.normal(0, 0.05, m.shape), 0, 1) * 255).astype(np.float32) / 255 for m in (interior, boundary, vectors)]
    assert postprocess_vector._as_uint8(*noisy) is not None
    assert np.array_equal(instance_map(*noisy), postprocess_vector.python_instance_map(*noisy))


def test_float_maps_that_are_not_8_bit_stay_in_python():
    from inference import postprocess_vector

    interior, boundary, vectors = two_touching_discs()
    assert postprocess_vector._as_uint8(interior * 0.999, boundary, vectors) is None
    assert postprocess_vector._as_uint8(interior[:, :-1], boundary[:, :-1], vectors[:, :, :-1]) is None
