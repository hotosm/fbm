"""Test-time augmentation: a model's maps averaged over turned and mirrored copies of the tiles (`make-predictions --tta N`).

Each copy is the tiles turned by k quarter turns, mirrored first or not; its maps are turned back the same way before the
maps of all copies are averaged, the stored channels and the polygon input (`Prediction.work`) alike, so the buildings are
found in the averaged maps. N is 1 (no augmentation), 2 (a mirror), 4 (the quarter turns) or 8 (all of them), and a pass
costs N times the model's time; the polygons, which are made in the worker processes meanwhile, cost the same.

A model whose `work` holds a vector field (the vector watershed of the by-dataset models) names its x and y maps in
`PredictionModel.vector_work`, stored as (v + 1) / 2: turning the map back also turns the vectors, a mirror flips their x.
Arrays are indexed [..., row, column], with x to the right and y down.
"""

import numpy as np

from predictions.model import Prediction, PredictionModel

# (quarter turns, mirrored first) of the copies, for each N
TRANSFORMS: dict[int, tuple[tuple[int, bool], ...]] = {
    1: ((0, False),),
    2: ((0, False), (0, True)),
    4: ((0, False), (1, False), (2, False), (3, False)),
    8: tuple((k, m) for m in (False, True) for k in range(4)),
}


def _turn(a: np.ndarray, k: int, vector: tuple[int, int] | None = None) -> np.ndarray:
    """`a` (..., H, W) turned by k quarter turns counter-clockwise as np.rot90 does; with `vector`, the x and y maps (along
    axis 1, as decoded vectors) are turned with it: a quarter turn takes (x, y) to (y, -x)."""
    a = np.rot90(a, k, axes=(-2, -1))
    if vector is not None and k % 4:
        x, y = a[:, vector[0]].copy(), a[:, vector[1]].copy()
        a = a.copy()
        a[:, vector[0]], a[:, vector[1]] = {1: (y, -x), 2: (-x, -y), 3: (-y, x)}[k % 4]
    return a


def _mirror(a: np.ndarray, vector: tuple[int, int] | None = None) -> np.ndarray:
    """`a` (..., H, W) mirrored left to right; with `vector`, the x map (along axis 1) is negated."""
    a = np.flip(a, -1)
    if vector is not None:
        a = a.copy()
        a[:, vector[0]] = -a[:, vector[0]]
    return a


def forward(tiles: np.ndarray, k: int, mirrored: bool) -> np.ndarray:
    """The copy of (B, H, W, 3) tiles: mirrored, then turned."""
    t = np.moveaxis(tiles, -1, 1)  # the image axes last, as for the maps
    t = _turn(_mirror(t) if mirrored else t, k)
    return np.ascontiguousarray(np.moveaxis(t, 1, -1))


def back(maps: np.ndarray, k: int, mirrored: bool, vector: tuple[int, int] | None = None) -> np.ndarray:
    """(B, ..., H, W) maps of a copy, turned back to the tiles: turned by -k, then mirrored."""
    maps = _turn(maps, -k, vector)
    return _mirror(maps, vector) if mirrored else maps


def predict(model: PredictionModel, tiles: np.ndarray, n: int) -> Prediction:
    """`model.predict` of (B, SIZE, SIZE, 3) tiles, averaged over the N copies of `TRANSFORMS`."""
    if n not in TRANSFORMS:
        raise ValueError(f"tta must be one of {sorted(TRANSFORMS)}, not {n}")
    if n == 1:
        return model.predict(tiles)
    channels: dict[str, np.ndarray] = {}
    work: np.ndarray | None = None
    dtype = None
    for k, mirrored in TRANSFORMS[n]:
        p = model.predict(forward(tiles, k, mirrored))
        for name, c in p.channels.items():
            channels[name] = channels.get(name, 0) + back(c.astype(np.float32), k, mirrored)
        dtype = p.work.dtype
        scale = 255.0 if dtype == np.uint8 else 1.0
        w = p.work.astype(np.float32) / scale
        if model.vector_work is not None:  # decoded, so turning and mirroring are plain signs
            w[:, list(model.vector_work)] = w[:, list(model.vector_work)] * 2 - 1
        w = back(w, k, mirrored, model.vector_work)
        work = w if work is None else work + w
    assert work is not None and dtype is not None
    work /= n
    if model.vector_work is not None:
        work[:, list(model.vector_work)] = (work[:, list(model.vector_work)] + 1) / 2
    stored = np.clip(np.rint(work * 255), 0, 255) if dtype == np.uint8 else work
    return Prediction({name: np.ascontiguousarray(c / n) for name, c in channels.items()}, np.ascontiguousarray(stored.astype(dtype)))
