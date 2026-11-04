import io
from pathlib import Path

import pytest
import shapely
import shapely.affinity
from shapely.geometry import box

from pipeline.base import Key
from pipeline.review import suggest
from pipeline.review.scan import TOP, best, project_findings
from pipeline.review.suggest import Step, Suggestion, wholes
from pipeline.steps import suggestions
from pipeline.steps.add_labels import square
from pipeline.steps.building_rotation import turned
from pipeline.steps.common import AuditTile, Issue, Shape
from pipeline.tile import tile_bounds

X, Y, PROJECT = 361313, 199746, 7
A, B = (PROJECT, X, Y), (PROJECT, X + 1, Y)


def models(*shapes: Shape) -> list[list[Shape]]:
    return [list(shapes) for _ in range(4)]


def tile(key: Key, labels: list[Shape], buildings: list[Shape]) -> AuditTile:
    return AuditTile(key, labels, models(*buildings))


def test_a_label_across_a_tile_border_is_one_building() -> None:
    tiles = {A: tile(A, [Shape(box(200, 100, 256, 120), True, 1.0, 5)], []), B: tile(B, [Shape(box(0, 100, 30, 120), True, 1.0, 5)], [])}
    home, whole = wholes(tiles)[5]
    assert home == A and whole.bounds == pytest.approx((200, 100, 256 + 30, 120))  # the piece in B in the pixels of A


def test_a_rotation_is_found_as_a_whole_building_in_lon_lat() -> None:
    label, roof = box(100, 100, 130, 124), turned(box(100, 100, 130, 124), 14, 0, 0)
    tiles = {A: tile(A, [Shape(label, False, 1.0, 5), Shape(box(10, 10, 30, 30), False, 1.0, 6)], [Shape(roof)])}
    [suggestion] = suggestions.suggest_rotations(tiles)
    assert (suggestion.kind, suggestion.action, suggestion.osm_id, suggestion.key) == ("rotate", "modify", 5, A)
    assert suggestion.before is not None and suggestion.before.equals(label) and abs(float(str(suggestion.data["angle"])) - 14) <= 2

    [finding] = project_findings(tiles, ["rotate"], "v1.0.34", {"name": "p"})
    west, south, east, north = tile_bounds(X, Y)
    assert finding.id == f"v1.0.34/rotate-{PROJECT}-5" and finding.source_version == "v1.0.34" and finding.data["name"] == "p"
    assert finding.before_wkt is not None and finding.after_wkt is not None
    assert west < shapely.from_wkt(finding.before_wkt).bounds[0] < east and south < shapely.from_wkt(finding.before_wkt).bounds[1] < north
    assert (
        len(finding.labels_wkt) == 1 and len(finding.models_wkt) == 1
    )  # the other label, and the building of the model; not the label itself


def test_a_label_far_from_a_free_building_is_moved_onto_it() -> None:
    free = Shape(box(180, 100, 210, 124))
    tiles = {A: tile(A, [Shape(box(60, 100, 90, 124), False, 1.0, 9)], [free])}
    [suggestion] = suggestions.suggest_far(tiles)
    assert suggestion.kind == "far" and suggestion.osm_id == 9 and suggestion.after is not None
    assert suggestion.after.centroid.distance(free.geometry.centroid) < 4 and suggestion.score > 0.9


def test_a_square_building_with_no_label_gets_a_square_to_add() -> None:
    tiles = {A: tile(A, [], [Shape(square(128, 128, 25, 20))])}
    [suggestion] = suggestions.suggest_squares(tiles)
    assert (suggestion.kind, suggestion.action, suggestion.osm_id, suggestion.before) == ("square", "add", None, None)
    [finding] = project_findings(tiles, ["square"], "v1", {})
    assert finding.id.startswith(f"v1/square-{PROJECT}-") and finding.before_wkt is None and finding.after_wkt is not None


def test_an_audit_detector_without_a_fix_makes_findings_that_only_doubt_an_area() -> None:
    def detect(tile: AuditTile) -> list[Issue]:
        return [
            Issue("geometry", tile.key, box(50, 50, 80, 70), 0.6, {"p": 0.5}),
            Issue("geometry", tile.key, box(150, 50, 180, 70), 0.05),
        ]  # the second is noise

    tiles = {A: tile(A, [], [])}
    [suggestion] = suggestions.detector_step(detect)(tiles)
    assert (suggestion.kind, suggestion.action, suggestion.after, suggestion.score) == ("geometry", "none", None, 0.6)


def test_a_building_found_twice_is_one_finding_with_the_higher_score(monkeypatch: pytest.MonkeyPatch) -> None:
    label = box(100, 100, 130, 124)

    def make(score: float, osm_id: int = 5) -> Suggestion:
        return Suggestion("shift", "modify", A, osm_id, label, shapely.affinity.translate(label, 5, 0), score)

    def weak(_: object) -> list[Suggestion]:
        return [make(0.4), make(0.7, 6)]

    def strong(_: object) -> list[Suggestion]:
        return [make(0.9)]

    for name, step in (("weak", weak), ("strong", strong)):
        monkeypatch.setitem(suggestions.STEPS, name, step)
    tiles = {A: tile(A, [Shape(label, False, 1.0, 5)], [])}
    found = sorted(project_findings(tiles, ["weak", "strong"], "v1", {}), key=lambda f: f.id)
    assert [(f.id, f.score) for f in found] == [(f"v1/shift-{PROJECT}-5", 0.9), (f"v1/shift-{PROJECT}-6", 0.7)]
    assert suggest.suggestion_id(make(0.1), "v1") == found[0].id  # the id does not depend on the score or the run
    assert suggest.suggestion_id(make(0.1), "v2") != found[0].id  # but on the version: the next one has its own findings, with no votes


def test_every_step_is_registered_by_the_kind_it_makes() -> None:
    steps: dict[str, Step] = suggestions.STEPS
    assert set(steps) == {"square", "replace", "shift", "far", "rotate", "empty", "ghost", "shedding", "merging", "geometry"}


def test_from_a_step_to_a_compiled_version(tmp_path: Path) -> None:
    """A step finds a turned roof, a reviewer approves it, and the compile turns the label: the whole chain, on a synthetic dataset."""
    from PIL import Image

    from pipeline.base import Building
    from pipeline.layout import Dataset, TileInput, add_tile_to_project, build_table, from_pieces, project_entry, to_pieces, write_version
    from pipeline.review.compile import run
    from pipeline.review.schema import Vote
    from pipeline.steps.common import iou, label_shapes, to_lonlat, to_pixels

    label, roof = box(100, 100, 130, 124), turned(box(100, 100, 130, 124), 14, 0, 0)
    projects = {PROJECT: project_entry("Project", "Liberia", "HOT", "https://tiles.example/{z}/{x}/{y}")}
    add_tile_to_project(projects[PROJECT], X, Y)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="JPEG")
    pieces = to_pieces([Building(5, to_lonlat(label, A))], X, Y)
    rows: list[TileInput] = [{"project_id": PROJECT, "tile_x": X, "tile_y": Y, "image": buf.getvalue(), "labels": pieces}]
    source = tmp_path / "v1.0.34"
    write_version({"train": build_table(rows)}, projects, source, version=1.0, label="v1.0.34", repo="x/y")
    version = str(Dataset(root=source).manifest["dataset"]["revision"])

    tiles = {A: AuditTile(A, label_shapes(pieces, A), models(Shape(roof)))}
    findings = project_findings(tiles, ["rotate"], version, {})
    assert [f.id for f in findings] == [f"{version}/rotate-{PROJECT}-5"]
    review = tmp_path / "review"
    (review / "findings").mkdir(parents=True)
    (review / "votes").mkdir()
    (review / "findings" / "r1.jsonl").write_text("".join(f.model_dump_json() + "\n" for f in findings))
    vote = Vote(finding_id=findings[0].id, user="a", verdict="apply", at="1")
    (review / "votes" / "a.jsonl").write_text(vote.model_dump_json() + "\n")

    run(str(source), version, review, tmp_path / "build", "v1.1")
    [tile] = Dataset(root=tmp_path / "build" / "v1.1").tiles([0])
    [result] = from_pieces(to_pieces(tile.buildings, X, Y))
    assert result.osm_id == 5 and iou(to_pixels(result.geometry, A), roof) > 0.9 > iou(label, roof)  # the label now sits on the roof


def test_only_the_surest_of_each_kind_are_kept() -> None:
    label = box(100, 100, 130, 124)
    tiles = {A: tile(A, [Shape(label, False, 1.0, 5)], [])}
    base = suggest.to_finding(Suggestion("shift", "modify", A, 5, label, label, 0.5), tiles, "v1", {})
    findings = [
        base.model_copy(update={"id": f"v1/{kind}-{i}", "kind": kind, "score": i / (TOP + 50)})
        for kind in ("far", "empty")
        for i in range(TOP + 50)
    ]
    kept = best(findings)
    assert len(kept) == 2 * TOP and {f.kind for f in kept} == {"far", "empty"}
    assert min(f.score for f in kept if f.kind == "far") == 50 / (TOP + 50)  # the 50 lowest of each kind are gone


def test_a_label_that_most_models_draw_nothing_under_is_over_nothing() -> None:
    house, ghost = box(100, 100, 130, 124), box(40, 40, 70, 70)
    labels = [
        Shape(house, False, 1.0, 5),
        Shape(ghost, False, 1.0, 6),
        Shape(box(0, 100, 30, 120), True, 1.0, 7),
    ]  # the last is cut by the tile border
    seen_by_all = tile(A, labels, [Shape(house)])
    [suggestion] = suggestions.suggest_empty({A: seen_by_all})
    assert (suggestion.kind, suggestion.action, suggestion.osm_id, suggestion.after) == ("empty", "remove", 6, None)
    two_models_see_it = AuditTile(A, labels, [[Shape(house), Shape(ghost)], [Shape(house), Shape(ghost)], [Shape(house)], [Shape(house)]])
    assert [s.osm_id for s in suggestions.suggest_empty({A: two_models_see_it})] == []  # only two models are blind to it: not enough
