import io
from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
from PIL import Image
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, Key
from pipeline.ignore import read_ignore
from pipeline.layout import (
    Dataset,
    TileInput,
    add_tile_to_project,
    build_table,
    check_version,
    from_pieces,
    project_entry,
    to_pieces,
    write_version,
)
from pipeline.review.compile import FIRST_ID, apply_changes, resolve, run
from pipeline.review.schema import Finding, Vote, read_findings, read_votes
from pipeline.tile import tile_bounds

X, Y = 361313, 199746
PROJECT = 1


def jpeg(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def square(x: int, y: int, fx: tuple[float, float], fy: tuple[float, float]) -> shapely.Polygon:
    """The part fx, fy (fractions from the west and from the north) of tile (x, y), in lon/lat."""
    west, south, east, north = tile_bounds(x, y)
    w, h = east - west, north - south
    return box(west + fx[0] * w, north - fy[1] * h, west + fx[1] * w, north - fy[0] * h)


def wkt(g: shapely.Polygon) -> str:
    return shapely.to_wkt(g, rounding_precision=10)


LABELS = {  # osm_id -> where, in tile X
    10: square(X, Y, (0.1, 0.3), (0.1, 0.3)),
    11: square(X, Y, (0.5, 0.7), (0.1, 0.3)),
    12: square(X, Y, (0.1, 0.3), (0.6, 0.8)),
    13: square(X, Y, (0.5, 0.7), (0.6, 0.8)),
}


def finding(
    finding_id: str, kind: str, action: str, osm_id: int | None, version: str, before: shapely.Polygon | None, after: shapely.Polygon | None
) -> Finding:
    return Finding.model_validate(
        {
            "id": finding_id, "kind": kind, "action": action, "project": PROJECT, "tile_x": X, "tile_y": Y, "osm_id": osm_id,
            "before_wkt": None if before is None else wkt(before), "after_wkt": None if after is None else wkt(after), "source_version": version,
            "score": 0.9, "data": {}, "labels_wkt": [], "models_wkt": [],
        }
    )  # fmt: skip


def vote(finding_id: str, user: str, verdict: str, at: str = "1", edit: shapely.Polygon | None = None) -> Vote:
    return Vote.model_validate(
        {"finding_id": finding_id, "user": user, "verdict": verdict, "at": at, "edit_wkt": None if edit is None else wkt(edit)}
    )


def make_version(tmp_path: Path) -> tuple[Path, str]:
    projects = {PROJECT: project_entry("Project", "Liberia", "HOT", "https://tiles.example/{z}/{x}/{y}")}
    rows: list[TileInput] = []
    for i in range(3):
        add_tile_to_project(projects[PROJECT], X + i, Y)
        labels = (
            [Building(osm, g) for osm, g in LABELS.items()] if i == 0 else [Building(500 + i, square(X + i, Y, (0.4, 0.6), (0.4, 0.6)))]
        )
        rows.append({"project_id": PROJECT, "tile_x": X + i, "tile_y": Y, "image": jpeg(i), "labels": to_pieces(labels, X + i, Y)})
    source = tmp_path / "v1.0.34"
    write_version({"train": build_table(rows)}, projects, source, version=1.0, label="v1.0.34", repo="x/y")
    return source, str(Dataset(root=source).manifest["dataset"]["revision"])


def labels_of(ds: Dataset) -> dict[Key, dict[int, BaseGeometry]]:
    return {t.meta.key: {b.osm_id: b.geometry for b in t.buildings} for t in ds.tiles(range(len(ds)))}


def test_what_the_votes_come_to_decides_each_finding() -> None:
    findings = [
        finding("applied", "shift", "modify", 11, "v1", LABELS[11], LABELS[11]),
        finding("kept", "shift", "modify", 12, "v1", LABELS[12], LABELS[12]),
        finding("open", "shift", "modify", 13, "v1", LABELS[13], LABELS[13]),
        finding("disagree", "shift", "modify", 10, "v1", LABELS[10], LABELS[10]),
        finding("no fix", "geometry", "none", None, "v1", LABELS[10], None),
        finding("older", "shift", "modify", 10, "v0", LABELS[10], LABELS[10]),
    ]
    votes = [
        vote("applied", "a", "apply"),
        vote("kept", "a", "original"),
        vote("disagree", "a", "apply"),
        vote("disagree", "b", "original"),
        vote("no fix", "a", "apply"),
        vote("older", "a", "apply"),
        vote("gone", "a", "apply"),
    ]
    result = resolve(findings, votes, "v1")
    assert [f.id for f, _ in result.applied] == ["applied"] and result.confirmed == 1
    assert sorted(f.id for f in result.open) == ["disagree", "no fix", "open"]
    assert result.nothing_to_apply == 1 and result.other_version == 1 and result.orphans == 1


def test_changes_are_made_across_tiles_and_a_label_is_changed_once() -> None:
    tiles = {(PROJECT, X + i, Y): to_pieces([Building(osm, g) for osm, g in LABELS.items()] if i == 0 else [], X + i, Y) for i in range(2)}
    east = square(X + 1, Y, (0.2, 0.4), (0.2, 0.4))
    east_far = square(X + 1, Y, (0.6, 0.8), (0.6, 0.8))
    applied = [
        (finding("remove", "empty", "remove", 10, "v1", LABELS[10], None), None),
        (finding("move", "far", "modify", 11, "v1", LABELS[11], LABELS[11]), wkt(east)),  # drawn by the reviewer, in the next tile
        (finding("add", "square", "add", None, "v1", None, east), None),
        (finding("again", "shift", "modify", 10, "v1", LABELS[10], LABELS[10]), None),  # the label is gone already
        (finding("lost", "shift", "modify", 999, "v1", LABELS[10], LABELS[10]), None),  # and this one never was
        (
            finding("ghost", "empty", "remove", 12, "v1", LABELS[12], None),
            wkt(east_far),
        ),  # removed, but the reviewer drew it where it belongs: it is moved
    ]
    after, made, failed = apply_changes(tiles, applied, FIRST_ID)
    first, second = (from_pieces(after[(PROJECT, X + i, Y)]) for i in range(2))
    assert sorted(b.osm_id for b in first) == [13]  # 10 removed, 11 and 12 gone from the tile they were in
    assert sorted(b.osm_id for b in second) == [11, 12, FIRST_ID]  # 11 and 12 where the reviewer put them, and the new label
    assert [f.id for f in made] == ["remove", "move", "add", "ghost"] and [f.id for f in failed] == ["again", "lost"]


def test_a_compile_applies_what_was_approved_and_ignores_what_is_open(tmp_path: Path) -> None:
    source, version = make_version(tmp_path)
    moved = square(X + 1, Y, (0.1, 0.3), (0.1, 0.3))
    findings = [
        finding("remove", "empty", "remove", 10, version, LABELS[10], None),
        finding("move", "far", "modify", 11, version, LABELS[11], LABELS[11]),
        finding("kept", "rotate", "modify", 12, version, LABELS[12], LABELS[12]),
        finding("open", "shift", "modify", 13, version, LABELS[13], shapely.affinity.translate(LABELS[13], 0.00001, 0)),
        finding("add", "square", "add", None, version, None, moved),
        finding("older", "empty", "remove", 12, "v0.9", LABELS[12], None),
    ]
    votes = [
        vote("remove", "a", "apply"),
        vote("move", "a", "apply", "1", moved),
        vote("move", "b", "apply", "2", moved),
        vote("kept", "a", "original"),
        vote("add", "a", "apply"),
        vote("older", "a", "apply"),
    ]
    review = tmp_path / "review"
    (review / "findings").mkdir(parents=True)
    (review / "votes").mkdir()
    (review / "findings" / "r1.jsonl").write_text("".join(f.model_dump_json() + "\n" for f in findings))
    (review / "votes" / "a.jsonl").write_text("".join(v.model_dump_json() + "\n" for v in votes if v.user == "a"))
    (review / "votes" / "b.jsonl").write_text("".join(v.model_dump_json() + "\n" for v in votes if v.user == "b"))
    assert len(read_findings(review)) == 6 and len(read_votes(review)) == 6

    manifest = run(str(source), version, review, tmp_path / "build", "v1.1")
    out = tmp_path / "build" / "v1.1"
    old, new = Dataset(root=source), Dataset(root=out)
    assert check_version(out) == [] and manifest["dataset"]["revision"] == "v1.1"
    assert manifest["dataset"].get("derived_from") == {"version": 1.0, "steps": ["review"]}
    now, was = labels_of(new), labels_of(old)
    assert sorted(now[(PROJECT, X, Y)]) == [
        12,
        13,
    ]  # 10 removed and 11 moved away; 12 was confirmed and 13 is only doubted; "older" did nothing
    assert sorted(now[(PROJECT, X + 1, Y)]) == [11, 501, FIRST_ID]  # 11 where it was drawn, the new label
    assert now[(PROJECT, X + 2, Y)] == was[(PROJECT, X + 2, Y)]
    images = {name: [r["image"] for r in ds.rows(range(len(ds)))] for name, ds in (("old", old), ("new", new))}
    assert images["new"] == images["old"]
    areas = read_ignore(out / "ignore.parquet")
    assert list(areas) == [(PROJECT, X, Y)] and {a.kind for a in areas[(PROJECT, X, Y)]} == {
        "shift"
    }  # only the open one, of a kind with a lift
    with pytest.raises(FileExistsError):  # a version is written once: a second compile to the same name does not write over the first
        run(str(source), version, review, tmp_path / "build", "v1.1")
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "ignore.parquet", "manifest.json", "tiles"]  # nothing but the version
