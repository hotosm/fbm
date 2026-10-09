import numpy as np

from inference.postprocess import MIN_INSTANCE_AREA, building_mask, instance_map


def maps(size: int = 64):
    return np.zeros((size, size), np.float32), np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)


def test_no_buildings_gives_an_empty_map():
    interior, boundary, contact = maps()
    assert not instance_map(interior, boundary, contact).any()
    assert not building_mask(interior, boundary, contact).any()


def test_one_building_is_one_instance_covering_its_whole_footprint():
    interior, boundary, contact = maps()
    interior[20:40, 20:40] = 0.9
    inst = instance_map(interior, boundary, contact)
    assert set(np.unique(inst)) == {0, 1}
    assert (inst[20:40, 20:40] == 1).all()
    assert building_mask(interior, boundary, contact).sum() == inst.astype(bool).sum()


def test_a_contact_dam_splits_two_buildings_that_touch():
    interior, boundary, contact = maps()
    interior[20:40, 10:54] = 0.9  # one blob of interior...
    contact[20:40, 30:34] = 0.9  # ...with a dam through the middle
    interior[20:40, 30:34] = 0.4  # where the model is unsure of the interior too
    inst = instance_map(interior, boundary, contact)
    assert set(np.unique(inst)) == {0, 1, 2}
    assert inst[30, 15] != inst[30, 50]
    assert inst[30, 15] > 0 and inst[30, 50] > 0
    assert (inst[30, 29:31] == inst[30, 15]).all() and (inst[30, 33:35] == inst[30, 50]).all()  # each side floods up to the dam


def test_without_a_dam_the_same_blob_stays_one_building():
    interior, boundary, contact = maps()
    interior[20:40, 10:54] = 0.9
    assert set(np.unique(instance_map(interior, boundary, contact))) == {0, 1}


def test_a_speck_smaller_than_the_minimum_area_is_dropped():
    interior, boundary, contact = maps()
    side = int(np.sqrt(MIN_INSTANCE_AREA)) - 2
    interior[5 : 5 + side, 5 : 5 + side] = 0.9
    interior[30:50, 30:50] = 0.9
    inst = instance_map(interior, boundary, contact)
    assert inst[5, 5] == 0 and inst[40, 40] == 1
