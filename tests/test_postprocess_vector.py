import numpy as np
import pytest
from numpy.typing import NDArray

from inference.postprocess_vector import DEFAULT, Settings, gate, instance_map


def two_touching_discs(size: int = 96, radius: int = 20) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Interior and vectors of two discs that touch: each pixel's vector points at its disc's centre, stored as (v + 1) / 2."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    centres = [(48.0, 28.0), (48.0, 68.0)]
    nearest = np.argmin([np.hypot(yy - cy, xx - cx) for cy, cx in centres], axis=0)
    cy, cx = (np.choose(nearest, [c[0] for c in centres]), np.choose(nearest, [c[1] for c in centres]))
    dist = np.hypot(cy - yy, cx - xx)
    interior = (dist < radius).astype(np.float32)
    unit = np.stack([cx - xx, cy - yy]) / np.maximum(dist, 1e-6)
    return interior, np.zeros_like(interior), ((unit + 1) / 2 * interior).astype(np.float32)


def test_vectors_split_two_touching_buildings() -> None:
    interior, boundary, vectors = two_touching_discs()
    instances = instance_map(interior, boundary, vectors)
    assert instances.max() == 2
    assert instances[48, 28] != instances[48, 68] and instances[48, 28] > 0 and instances[48, 68] > 0
    assert (instances[interior == 0] == 0).all()


def test_no_buildings_give_an_empty_map() -> None:
    empty = np.zeros((64, 64), np.float32)
    assert not instance_map(empty, empty, np.zeros((2, 64, 64), np.float32)).any()


def test_settings_from_pairs_casts_to_the_type_of_each_setting() -> None:
    s = Settings.from_pairs(["FOOTPRINT_INTERIOR=0.38", "flow_min_px=10"])
    assert (s.footprint_interior, s.flow_min_px) == (0.38, 10) and isinstance(s.flow_min_px, int)
    assert s.flow_steps == DEFAULT.flow_steps


def test_settings_from_pairs_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="unknown settings"):
        Settings.from_pairs(["nope=1"])


def test_small_piece_gate() -> None:
    labels = np.zeros((64, 64), np.int32)
    interior = np.zeros((64, 64), np.float32)
    labels[2:22, 2:22] = 1  # 400 px: kept whatever its probabilities
    labels[30:40, 2:12] = 2  # 100 px, sure and standing out: kept
    labels[30:40, 20:30] = 3  # 100 px, never sure: dropped
    labels[50:55, 2:8] = 4  # 30 px: too small
    labels[30:40, 40:50] = 5  # 100 px, but its surroundings look like building: dropped
    interior[labels > 0] = 0.99
    interior[30:40, 20:30] = 0.9
    interior[29:41, 39:51] = np.where(labels[29:41, 39:51] == 5, 0.99, 0.5)
    counts = np.bincount(labels.ravel())
    keep = counts >= 300
    keep[0] = False
    gate(labels, interior, counts, keep, Settings(min_instance_area=300))
    assert keep.tolist() == [False, True, True, False, False, False]


def test_the_gate_changes_nothing_at_the_default_min_area() -> None:
    interior, boundary, vectors = two_touching_discs()
    off = Settings(small_max_interior=2.0)
    assert (instance_map(interior, boundary, vectors) == instance_map(interior, boundary, vectors, off)).all()


def test_the_settings_in_px_scale_with_the_map_and_the_probabilities_do_not() -> None:
    assert DEFAULT.scaled(512) == DEFAULT
    half = DEFAULT.scaled(256)
    assert (half.flow_steps, half.flow_min_px, half.min_instance_area, half.small_min_area) == (65, 3, 6, 12)
    assert (half.footprint_interior, half.footprint_border, half.small_max_interior) == (0.83, 0.05, 0.98)


def test_settings_tuned_for_256_px_maps_are_scaled_up_for_512_px_maps() -> None:
    up = Settings(flow_steps=65, flow_min_px=3, min_instance_area=6, small_min_area=12).scaled(512, 256)
    assert (up.flow_steps, up.flow_min_px, up.min_instance_area, up.small_min_area) == (130, 12, 24, 48)
