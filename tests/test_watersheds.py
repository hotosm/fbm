import numpy as np
import pytest

from predictions.models.watersheds import WATERSHEDS, Contact, Vector


def test_the_kinds_are_registered_by_name():
    assert set(WATERSHEDS) == {"contact", "vector"} and WATERSHEDS["vector"] is Vector and WATERSHEDS["contact"] is Contact


def test_each_kind_reports_its_outputs_and_settings():
    assert (Contact.outputs, Vector.outputs) == (3, 4)
    assert Vector.from_pairs(["flow_min_px=10"]).settings()["flow_min_px"] == 10
    assert "CONTACT_THRESH" in Contact.from_pairs([]).settings()


def test_contact_has_no_settings_to_change():
    with pytest.raises(SystemExit):
        Contact.from_pairs(["contact_thresh=0.3"])


def test_both_find_no_buildings_in_empty_maps():
    assert not Contact().instances(np.zeros((3, 64, 64), np.float32)).any()
    assert not Vector().instances(np.zeros((4, 64, 64), np.float32)).any()
