from pathlib import Path

import pytest
from test_review_compile import LABELS, finding, make_version

from pipeline.review.schema import add_findings, read_findings
from pipeline.review.versions import latest_of, next_after

LABEL = LABELS[10]


def test_the_latest_version_is_the_highest_number_not_the_last_name() -> None:
    assert latest_of(["v0.4", "v1.0", "v0.4.1", "main", "v1.0.9", "v1.0.10"]) == "v1.0.10"  # 10 comes after 9
    with pytest.raises(ValueError, match="no versions"):
        latest_of(["main"])


def test_the_next_version() -> None:
    assert next_after("v1.0") == "v1.0.1" and next_after("v1.0.35") == "v1.0.36" and next_after("v1.0.9") == "v1.0.10"


def test_a_scan_adds_only_what_is_new(tmp_path: Path) -> None:
    _, version = make_version(tmp_path)
    first, second = (
        finding(f"{version}/a", "shift", "none", None, version, LABEL, None),
        finding(f"{version}/b", "shift", "none", None, version, LABEL, None),
    )
    assert add_findings(tmp_path / "review", version, [first]) == 1
    assert add_findings(tmp_path / "review", version, [first, second]) == 1  # the first is there already, with its votes
    assert [f.id for f in read_findings(tmp_path / "review")] == [first.id, second.id]
    assert [p.name for p in (tmp_path / "review" / "findings").iterdir()] == [
        f"{version}.jsonl"
    ]  # one file for the version, not one for each scan
