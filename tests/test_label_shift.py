import pytest
from test_layout import square

from pipeline import label_shift

X, Y = 361313, 199746
HOME = (1, X, Y)


class Found:
    """A stand-in prediction set: `buildings` on tile HOME, none on the other tiles it covers."""

    def __init__(self, *buildings, tiles=(HOME,)):
        self.found = {HOME: [b.geometry for b in buildings]}
        self.tiles = set(tiles)

    def __contains__(self, key):
        return key in self.tiles

    def buildings(self, key):
        return self.found.get(key, [])


def refine(labels, found, known=(HOME,)):
    shapes = {(1, i): b.geometry for i, b in enumerate(labels)}
    return label_shift.refine(shapes, dict.fromkeys(shapes, HOME), set(known), found)


def test_a_label_off_its_building_moves_onto_it():
    moved = refine([square(X, Y, (0.40, 0.60), (0.40, 0.60))], Found(square(X, Y, (0.45, 0.65), (0.40, 0.60))))
    assert list(moved) == [(1, 0)]
    assert moved[(1, 0)]["iou_before"] < 0.75
    assert moved[(1, 0)]["iou_after"] > 0.95
    assert moved[(1, 0)]["dx"] > 0 and moved[(1, 0)]["dy"] == 0


def test_a_label_on_its_building_stays():
    assert not refine([square(X, Y, (0.40, 0.60), (0.40, 0.60))], Found(square(X, Y, (0.40, 0.60), (0.40, 0.60))))


def test_a_move_under_the_minimum_is_not_made():
    # about 0.6 m off at z19: it matches badly as the building is small, but the move is too short to be worth it
    moved = refine([square(X, Y, (0.40, 0.44), (0.40, 0.44))], Found(square(X, Y, (0.41, 0.45), (0.40, 0.44))))
    assert not moved


def test_a_building_another_label_sits_on_is_taken():
    on_it = square(X, Y, (0.45, 0.65), (0.40, 0.60))
    assert not refine([square(X, Y, (0.40, 0.60), (0.40, 0.60)), on_it], Found(on_it))


@pytest.mark.parametrize("known", [(HOME,), (HOME, (1, X + 1, Y))])
def test_a_label_is_not_moved_off_the_tiles_of_the_dataset(known):
    # the building is across the east border; only with the tile east of it in the dataset may the label move there
    moved = refine([square(X, Y, (0.82, 0.97), (0.40, 0.60))], Found(square(X, Y, (0.90, 1.05), (0.40, 0.60))), known)
    assert bool(moved) == (len(known) == 2)


def test_a_label_does_not_jump_onto_a_building_it_does_not_touch():
    # the building is 1.2 m east of the label and a 4.8 m shift fits it exactly, but the label is not on it
    assert not refine([square(X, Y, (0.40, 0.47), (0.40, 0.47))], Found(square(X, Y, (0.48, 0.55), (0.40, 0.47))))


def test_a_label_between_two_buildings_that_both_fit_stays():
    own = square(X, Y, (0.43, 0.53), (0.40, 0.50))
    label = square(X, Y, (0.40, 0.50), (0.43, 0.53))
    assert refine([label], Found(own))
    assert not refine([label], Found(own, square(X, Y, (0.43, 0.53), (0.51, 0.61))))


def test_a_move_into_another_label_is_not_made():
    label = square(X, Y, (0.40, 0.50), (0.40, 0.50))
    found = Found(square(X, Y, (0.44, 0.54), (0.40, 0.50)))
    assert refine([label], found)
    # a small label east of it, on the edge of the building: moved, the label would cover it
    assert not refine([label, square(X, Y, (0.52, 0.58), (0.42, 0.48))], found)
