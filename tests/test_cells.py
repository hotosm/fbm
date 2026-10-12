import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_layout import jpeg, square

from pipeline.base import CellResult, TileMeta
from pipeline.layout import (
    Dataset,
    Tile,
    add_tile_to_project,
    build_table,
    check_version,
    project_entry,
    to_pieces,
    write_version,
)
from pipeline.predictions import PredictionSet
from pipeline.run import run
from pipeline.steps import best_copy as step

best_copy = step.BestCopy(PredictionSet())

X, Y = 361313, 199746


def tile(project: int, labels: int) -> Tile:
    meta = TileMeta(project, X, Y, 256, 256)
    return Tile(np.zeros((256, 256, 3), np.uint8), [square(X, Y, (0.1, 0.2), (0.1, 0.2))] * labels, meta, "train", b"")


@pytest.fixture
def scores(monkeypatch):
    """The model's IoU per project, set by the test; the model itself is never run."""
    found: dict[int, float] = {}
    monkeypatch.setattr(step.BestCopy, "model_iou", lambda self, t: found[t.meta.project_id])
    return found


def test_the_copy_that_agrees_best_with_the_model_is_kept(scores):
    scores.update({1: 0.4, 2: 0.7})
    result = best_copy([tile(1, 8), tile(2, 3)])
    assert result.keep == [(2, X, Y)]
    assert result.info[(1, X, Y)] == {"iou": 0.4, "labels": 8}


def test_on_a_tie_the_copy_with_more_labels_then_the_lower_project_is_kept(scores):
    scores.update({1: 0.5, 2: 0.5, 3: 0.5})
    assert best_copy([tile(1, 3), tile(2, 4)]).keep == [(2, X, Y)]
    assert best_copy([tile(3, 0), tile(1, 0)]).keep == [(1, X, Y)]


@pytest.mark.parametrize(("predicted", "expected"), [(False, 1.0), (True, 0.0)])
def test_a_tile_without_labels_scores_well_only_when_the_model_sees_no_building(predicted, expected):
    seen = np.zeros((256, 256), bool)
    seen[100:140, 100:140] = predicted
    predictions = SimpleNamespace(mask=lambda meta: seen)
    assert step.BestCopy(predictions).model_iou(tile(1, 0)) == expected


def shared_version(tmp_path):
    """Projects 1, 2 and 3 cover (X, Y), project 2's copy in the test split; 1 and 2 cover (X, Y + 1); 1 alone (X + 1, Y)."""
    tiles = [(1, X, Y, "train"), (2, X, Y, "test"), (3, X, Y, "train"), (1, X, Y + 1, "train"), (2, X, Y + 1, "train"), (1, X + 1, Y, "train")]
    rows, projects = [], {}
    for i, (project, x, y, split) in enumerate(tiles):
        add_tile_to_project(projects.setdefault(project, project_entry(f"P{project}", "Nepal", "HOT", "u")), x, y)
        rows.append({"project_id": project, "tile_x": x, "tile_y": y, "split": split, "image": jpeg(i, 32),
                     "labels": to_pieces([square(x, y, (0.2, 0.6), (0.2, 0.6))], x, y)})
    out = tmp_path / "v0"
    by_split = {split: build_table([r for r in rows if r["split"] == split]) for split in {r["split"] for r in rows}}
    write_version(by_split, projects, out, version=0, label="v0", repo="x/y")
    return out


def test_cell_steps_get_every_copy_of_a_shared_cell_in_turn(tmp_path):
    seen = []

    def drop_project_3(tiles):
        seen.append(("drop_project_3", sorted(t.meta.key for t in tiles)))
        return CellResult([t.meta.key for t in tiles if t.meta.project_id != 3], {t.meta.key: {"split": t.split} for t in tiles})

    def keep_highest_project(tiles):
        seen.append(("keep_highest_project", sorted(t.meta.key for t in tiles)))
        return CellResult([max(t.meta.key for t in tiles)])

    out = tmp_path / "out"
    manifest = run(out, steps=[], source=str(shared_version(tmp_path)), cell_steps=[drop_project_3, keep_highest_project])

    assert sorted(seen) == [  # across splits; the lone cell goes to no cell step
        ("drop_project_3", [(1, X, Y), (2, X, Y), (3, X, Y)]),
        ("drop_project_3", [(1, X, Y + 1), (2, X, Y + 1)]),
        ("keep_highest_project", [(1, X, Y), (2, X, Y)]),
        ("keep_highest_project", [(1, X, Y + 1), (2, X, Y + 1)]),
    ]
    assert check_version(out) == []
    new = Dataset(root=out)
    assert set(zip(*(new.keys.column(k).to_pylist() for k in ("project_id", "tile_x", "tile_y")), strict=True)) == {(2, X, Y), (2, X, Y + 1), (1, X + 1, Y)}
    assert manifest["dataset"]["derived_from"]["steps"] == ["test_cells", "test_cells"]
    with (out / "results.csv").open() as f:
        dropped = {(int(r["project_id"]), int(r["tile_x"]), int(r["tile_y"])): r["dropped_by"] for r in csv.DictReader(f)}
    assert dropped == {(1, X, Y): "test_cells", (2, X, Y): "", (3, X, Y): "test_cells", (1, X, Y + 1): "test_cells", (2, X, Y + 1): "", (1, X + 1, Y): ""}
    with (out / "cells.csv").open() as f:
        report = list(csv.DictReader(f))
    assert [(r["project_id"], r["split"]) for r in report if r["tile_y"] == str(Y)] == [("1", "train"), ("2", "test"), ("3", "train")]
    assert json.loads(report[2]["info"]) == {"test_cells": {"split": "train"}}  # project 3, dropped by the first step
