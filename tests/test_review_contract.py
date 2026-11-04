import pytest
import shapely

from pipeline.review.schema import Decision, Finding, Vote, decide, finding_id

SQUARE = "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))"


def make_finding(
    finding: str = "shift-1-5",
    action: str = "modify",
    before: str | None = SQUARE,
    after: str | None = SQUARE,
) -> Finding:
    return Finding.model_validate(
        {
            "id": finding, "kind": "shift", "action": action, "project": 1, "tile_x": 2, "tile_y": 3, "osm_id": 5,
            "before_wkt": before, "after_wkt": after, "source_version": "v1", "score": 0.9, "data": {},
            "labels_wkt": [], "models_wkt": [],
        }
    )  # fmt: skip


def vote(user: str, verdict: str, at: str, finding: str = "f", edit: str | None = None) -> Vote:
    return Vote.model_validate(
        {
            "finding_id": finding,
            "user": user,
            "verdict": verdict,
            "at": at,
            "edit_wkt": edit,
        }
    )


def test_geometry_has_to_fit_the_action() -> None:
    with pytest.raises(ValueError, match="before_wkt"):
        make_finding(action="add")
    with pytest.raises(ValueError, match="after_wkt"):
        make_finding(action="remove")
    with pytest.raises(ValueError, match="after_wkt"):
        make_finding(action="none")  # the area that is doubted, and nothing to change it to
    assert make_finding(action="add", before=None).before_wkt is None
    assert make_finding(action="none", after=None).after_wkt is None


def test_an_edit_goes_with_apply_only() -> None:
    with pytest.raises(ValueError, match="edit"):
        vote("a", "original", "1", edit=SQUARE)


def test_an_edit_is_a_valid_polygon() -> None:
    assert vote("a", "apply", "1", edit=SQUARE).edit_wkt == SQUARE
    for bad in (
        "POINT (1 2)",
        "POLYGON ((0 0, 1 1, 1 0, 0 1, 0 0))",
        "POLYGON EMPTY",
    ):  # a point, a bow tie, nothing
        with pytest.raises(ValueError, match="valid polygon"):
            vote("a", "apply", "1", edit=bad)


def test_finding_id_is_the_label_or_the_place() -> None:
    assert finding_id("v1.0.35", "empty", 7, 42, None) == "v1.0.35/empty-7-42"
    assert finding_id("v1", "square", 7, None, shapely.from_wkt(SQUARE)) == "v1/square-7-0.50000_0.50000"
    with pytest.raises(ValueError, match="geometry"):
        finding_id("v1", "square", 7, None, None)


def test_one_vote_decides_and_agreeing_votes_too() -> None:
    assert decide([vote("a", "apply", "1")])["f"] == Decision("apply", None)
    assert decide([vote("a", "apply", "1"), vote("b", "apply", "2", edit=SQUARE)])["f"] == Decision("apply", SQUARE)
    assert decide([vote("a", "original", "1")])["f"].outcome == "original"


def test_a_disagreement_leaves_it_open() -> None:
    assert (
        decide(
            [
                vote("a", "apply", "1"),
                vote("b", "apply", "2"),
                vote("c", "original", "3"),
            ]
        )["f"].outcome
        == "open"
    )
    assert decide([vote("a", "unsure", "1")])["f"].outcome == "open"


def test_the_latest_vote_of_a_reviewer_counts_and_unsure_does_not_block() -> None:
    votes = [
        vote("a", "original", "1"),
        vote("a", "apply", "3"),
        vote("b", "apply", "2"),
        vote("c", "unsure", "4"),
    ]
    assert decide(votes)["f"].outcome == "apply"  # a changed vote replaces the first, so nobody is against
