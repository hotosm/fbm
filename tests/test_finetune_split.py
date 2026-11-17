"""The pool of the fine-tuning benchmark: it grows from a labelled tile to the nearest ones, stops once it holds POOL_POLYGONS labels, and a fine-tune takes the shortest start of it."""

from itertools import pairwise
from pathlib import Path

import pytest

from finetune import recipe
from finetune.split import Project, pool_order


def _grid(side: int, labels_per_tile: int) -> tuple[list[int], list[int], list[int]]:
    xs = [x for x in range(side) for _ in range(side)]
    ys = [y for _ in range(side) for y in range(side)]
    return xs, ys, [labels_per_tile] * (side * side)


def test_the_pool_grows_from_the_seed_to_the_nearest_tiles_until_it_holds_enough_labels() -> None:
    xs, ys, labels = _grid(30, 10)
    order = pool_order(xs, ys, labels, seed=1)
    assert sum(labels[i] for i in order) >= recipe.POOL_POLYGONS > sum(labels[i] for i in order[:-1])
    start = order[0]
    distances = [(xs[i] - xs[start]) ** 2 + (ys[i] - ys[start]) ** 2 for i in order]
    assert distances == sorted(distances)


def test_the_seed_is_a_labelled_tile_and_the_same_for_the_same_seed() -> None:
    xs, ys, _ = _grid(30, 0)
    labels = [recipe.POOL_POLYGONS if i == 17 else 0 for i in range(len(xs))]
    assert pool_order(xs, ys, labels, seed=3) == [17]
    xs, ys, labels = _grid(30, 10)
    assert pool_order(xs, ys, labels, seed=5) == pool_order(xs, ys, labels, seed=5)


def test_a_project_with_too_few_labels_has_no_pool() -> None:
    xs, ys, labels = _grid(3, 1)
    with pytest.raises(ValueError, match="fewer than"):
        pool_order(xs, ys, labels, seed=0)


def test_a_fine_tune_takes_the_shortest_start_of_the_pool_with_enough_labels() -> None:
    project = Project(1, Path("unused"), [((0, 0), 5), ((1, 0), 0), ((0, 1), 30), ((1, 1), 200)])
    assert project.take(0) == []
    assert project.take(5) == [(0, 0)]
    assert project.take(6) == [(0, 0), (1, 0), (0, 1)]
    assert project.take(235) == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert project.labels_in(3) == 35
    with pytest.raises(SystemExit):
        project.take(236)


def test_larger_budgets_take_nested_whole_tiles() -> None:
    project = Project(1, Path("unused"), [((i, 0), 30) for i in range(27)])
    taken = [project.take(budget) for budget in (50, 100, 200, 300, 450)]
    assert [project.labels_in(len(tiles)) for tiles in taken] == [60, 120, 210, 300, 450]
    assert all(a == b[: len(a)] for a, b in pairwise(taken))
