import json
from pathlib import Path

import pytest

from golden import hub
from golden.hub import ReviewedTile


def test_pull_writes_the_committed_reviews_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out, repo = tmp_path / "out", tmp_path / "repo"
    out.mkdir()
    items = [{"rank": i, "key": f"1/{1000 + i}/2000", "stratum": "empty"} for i in range(3)]
    (out / "queue.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    (out / "queue.json").write_text(json.dumps({"dataset": "test"}))
    (repo / "reviews").mkdir(parents=True)
    tiles: list[ReviewedTile] = [
        {"rank": 1, "key": "1/1001/2000", "status": "accepted", "reviewed_at": "2026-10-13T10:00:00+00:00", "features": [{"osm_id": 5, "status": "moved", "rings": [[[10, 10], [50, 10], [50, 40], [10, 40]]]}]},
        {"rank": 0, "key": "1/1000/2000", "status": "rejected", "reviewed_at": "2026-10-13T10:01:00+00:00", "features": []},
    ]
    (repo / "reviews" / "0.json").write_text(json.dumps({"batch": 0, "reviewer": "ann", "tiles": tiles}))

    def snapshot_download(*args: object, **kwargs: object) -> str:
        return str(repo)

    monkeypatch.setattr(hub, "snapshot_download", snapshot_download)

    assert hub.pull(out, "x/y") == 2
    accepted = json.loads((out / "labels" / "1_1001_2000.geojson").read_text())
    assert accepted["properties"] | {"status": "accepted", "reviewer": "ann", "batch": 0} == accepted["properties"]
    [f] = accepted["features"]
    lon, lat = f["geometry"]["coordinates"][0][0]
    assert -180 < lon < 180 and -85 < lat < 85 and f["properties"]["osm_id"] == 5
    assert json.loads((out / "labels" / "1_1000_2000.geojson").read_text())["features"] == []
    assert hub.pull(out, "x/y") == 0
    assert len((out / "reviews.jsonl").read_text().splitlines()) == 2
