from collections import Counter
from collections.abc import Iterator

from golden.sample import TileFeatures, queue, sainte_lague, stratum, thresholds
from pipeline.base import Key


def tile(project: int, i: int, buildings: int = 5, area: float = 40.0, gap: float = 2.0, rect: float = 0.9) -> TileFeatures:
    empty = buildings == 0
    return TileFeatures(project, i, 0, "train", buildings, 0.1, None if empty else area, None if buildings < 2 else gap, None if empty else rect)


def tiles() -> list[TileFeatures]:
    out: list[TileFeatures] = []
    for i in range(600):  # a big project with many kinds of tile
        out.append(tile(1, i, buildings=[0, 3, 30][i % 3], area=[20.0, 80.0][i % 2], gap=[0.5, 5.0][i // 2 % 2], rect=[0.6, 0.95][i // 4 % 2]))
    for i in range(300):
        out.append(tile(2, i, buildings=10))
    for i in range(100):
        out.append(tile(3, i, buildings=0 if i % 10 == 0 else 4))
    return out


def test_every_tile_once_and_the_same_every_time() -> None:
    order, _, _ = queue(tiles(), seed=7)
    assert len(order) == len(set(order)) == 1000
    assert queue(tiles(), seed=7)[0] == order
    assert queue(tiles(), seed=8)[0] != order


def test_a_prefix_shares_the_projects_out_in_proportion() -> None:
    order, _, _ = queue(tiles())
    for n in (10, 100, 500):
        counts = Counter(k[0] for k in order[:n])
        for project, share in ((1, 0.6), (2, 0.3), (3, 0.1)):
            assert abs(counts[project] - share * n) <= 1


def test_the_first_tiles_of_a_project_are_of_different_kinds() -> None:
    order, strata, _ = queue(tiles())
    first = [strata[k] for k in order if k[0] == 1][:10]
    assert len(set(first)) >= 8


def test_strata() -> None:
    th = thresholds(tiles())
    assert stratum(tile(1, 0, buildings=0), th) == "empty"
    assert stratum(tile(1, 0, buildings=1, area=500.0, rect=0.5), th) == "few/large/sparse/irregular"
    assert stratum(tile(1, 0, buildings=50, area=5.0, gap=0.1, rect=1.0), th) == "many/small/dense/regular"


def test_sainte_lague_drops_a_group_that_runs_out() -> None:
    groups: dict[str, Iterator[Key]] = {"a": iter([(1, 0, 0)]), "b": iter([(2, i, 0) for i in range(5)])}
    out = list(sainte_lague(groups, {"a": 10.0, "b": 1.0}, len))
    assert out[0] == (1, 0, 0) and len(out) == 6
