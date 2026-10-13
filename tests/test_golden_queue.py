import json

import pytest

from golden import app
from golden.app import Conflict, Session


class Source:  # what Session needs of a TileSource when the review has no labels
    def to_geojson(self, key, features):
        return []

    def payload(self, key, saved):
        return {}


@pytest.fixture
def session(tmp_path):
    items = [{"rank": i, "key": f"1/{i}/0", "stratum": "empty"} for i in range(5)]
    (tmp_path / "queue.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    (tmp_path / "queue.json").write_text(json.dumps({"dataset": "test"}))
    return Session(tmp_path, 3, Source())


def test_each_reviewer_pops_their_own_tile_and_keeps_it(session):
    assert session.pop("a") == 0
    assert session.pop("b") == 1
    assert session.pop("a") == 0  # a reload gets the same tile
    session.submit(0, "accepted", [], "", "a")
    assert session.pop("a") == 2
    assert [it["held"] for it in session.state("a")["items"]] == [
        None,
        "other",
        "you",
        None,
    ]  # 3 is next


def test_a_tile_left_idle_goes_back_into_the_queue(session, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(app.time, "time", lambda: now[0])
    assert session.pop("a") == 0
    now[0] += app.CLAIM_TTL - 1
    session.hold(0, "a")
    now[0] += app.CLAIM_TTL - 1
    assert session.pop("b") == 1  # a renewed the hold
    now[0] += app.CLAIM_TTL + 1
    assert session.pop("c") == 0
    with pytest.raises(Conflict):
        session.submit(0, "accepted", [], "", "a")
    with pytest.raises(Conflict):
        session.hold(0, "a")


def test_the_set_is_done_after_n_accepted(session):
    for _ in range(3):
        session.submit(session.pop("a"), "accepted", [], "", "a")
    assert session.pop("b") is None
    assert json.loads((session.out / "labels" / "1_0_0.geojson").read_text())["properties"]["reviewer"] == "a"
