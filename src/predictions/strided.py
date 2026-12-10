"""Predictions on strided windows, merged back into the tiles: what `generate-predictions` does.

The model sees windows of SIZE px that overlap, laid over each project's tiles as one picture (the tiles of every split, side by side), and the maps of a
tile are the blend of the maps of the windows that cover it, each pixel weighted by a Gaussian over the window (a pixel near a window's edge counts almost
nothing: the next window has it nearer the middle) so what is stored is as if the model had seen the tile with its neighbours around it. The files are the
same as for plain tiles: one row per tile, with the blended channels and the polygons that the watershed makes from the blended maps. There are no seams at tile
borders, and a building cut by the border is found from both sides.

The buildings are found on the blended channels of the tile and MARGIN px around it, taken from its neighbours (the channels are the ones the files store, 4 bit, so the polygons can be made from the files again), and cut to the tile (`geo.vectorise(margin=)`): a building across a tile's
edge is the same shape from both tiles, and its two pieces meet exactly at the edge. A building that reaches further out than MARGIN is cut by the map's edge, on the far side.

Where the project has no tile (a gap between validated tasks, the edge of the project), the window is filled with the nearest pixels of a tile that is there, which the
model finds less strange than black, and those pixels get weight 0, so they say nothing about the tiles they were copied for.

A model with `surround` px of the map around a tile (v1.1-e) has no stride: its window is a tile with its surroundings (SIZE + 2 * surround px) and predicts maps for all of it. The maps of the tile
are then the blend of its own window and the neighbours' windows, which reach `surround` px into it: each tile is predicted once, and its margin is merged with the neighbours' as they are predicted.
Where the project has no tile around a tile the window is black (as in training) and has weight 0.

A window is predicted once: its maps are kept while tiles next to it still need them. The blend needs channels that are linear in the pixels (probabilities, a vector field).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Iterator

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from pipeline.layout import Dataset
from predictions import tta
from predictions.format import SIZE, to_levels
from predictions.model import Prediction, PredictionModel
from predictions.tiles import Batch, TileStream

STRIDE = 224  # px between windows of SIZE: 49 windows for 25 tiles (5 x 5) instead of 100 at 170 (two thirds, as in dinov3-hot and in v1.1-d and before): 0.003-0.005 PQ less, half the time; `--stride 170` is the old layout
STRIDE_Y = STRIDE  # px between the windows down the picture, when `--stride 224x250` sets another: 42 windows for 25 tiles (7 x 6), 0.007-0.010 PQ less than 100 on all buildings
ALIGNED = False  # one window per tile, on the tile and no margin (`generate-predictions --aligned`): a quarter of the windows, buildings across a tile edge are joined later (scripts/seam_eval.py)
MARGIN = 64  # px (of SIZE) around a tile whose maps are blended too, for the buildings that cross its edge
SIGMA = 0.125  # of the window: the Gaussian that weights a window's pixels
WINDOW_BATCH = 16  # windows per model call

type Corner = tuple[int, int]  # (x, y) of a window in px of the project's picture, in steps of STRIDE from the project's first tile
type Window = tuple[NDArray[np.float32], NDArray[np.float32]]  # a window's channels (C, SIZE, SIZE) and its weights (SIZE, SIZE)


def kernel(size: int = SIZE, sigma: float = SIGMA) -> NDArray[np.float32]:
    """The weight of the pixels of a window: 1 in the middle, nearly 0 at the edge."""
    w = np.exp(-0.5 * ((np.arange(size) - (size - 1) / 2) / (sigma * size)) ** 2)
    return np.outer(w, w).astype(np.float32)


def corners(
    project_tiles: NDArray[np.int64], x: int, y: int, margin: int = 0, window: int = SIZE, present: Collection[tuple[int, int]] = ()
) -> list[Corner]:
    """The windows that touch tile (x, y) of a project and `margin` px around it, as steps of `STRIDE` from the project's first tile column and row, less half a window.
    A window larger than SIZE is a tile with its surroundings: the corners of the tiles in `present` (the project's tiles) whose window touches the tile and its margin."""
    if window != SIZE:
        around = (window - SIZE) // 2
        reach = -(-(margin + around) // SIZE)  # tiles
        return [
            (tx * SIZE - around, ty * SIZE - around)
            for tx in range(x - reach, x + reach + 1)
            for ty in range(y - reach, y + reach + 1)
            if (tx, ty) in present
        ]
    if ALIGNED:
        return [(x * SIZE, y * SIZE)]
    origin = (int(project_tiles[:, 0].min()) * SIZE - SIZE // 2, int(project_tiles[:, 1].min()) * SIZE - SIZE // 2)
    out: list[Corner] = []
    spans: list[list[int]] = []
    for tile, start, step in zip((x, y), origin, (STRIDE, STRIDE_Y), strict=True):
        low = -((start - (tile * SIZE - margin - SIZE + 1)) // step)  # ceil: the first window with a pixel in the tile
        high = (tile * SIZE + SIZE + margin - 1 - start) // step  # floor: the last
        spans.append([start + k * step for k in range(low, high + 1)])
    for cx in spans[0]:
        for cy in spans[1]:
            out.append((cx, cy))
    return out


def fill(canvas: NDArray[np.uint8], valid: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """The picture with the pixels that are not `valid` copied from the nearest valid one."""
    if valid.all() or not valid.any():
        return canvas
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return np.ascontiguousarray(canvas[nearest[0], nearest[1]])


class StridedStream(TileStream):
    """`TileStream` whose batches come with their predictions: the blend of strided windows (see the module docstring)."""

    stride = STRIDE

    def __init__(self, dataset: Dataset, model: PredictionModel, sample: int = 0, decoders: int = 6) -> None:
        super().__init__(dataset, sample, decoders)
        self.model = model
        self._row = {(int(p), int(x), int(y)): i for i, (p, x, y) in enumerate(zip(self.project, self.x, self.y, strict=True))}
        self._by_project: dict[int, NDArray[np.int64]] = {
            int(p): np.column_stack([self.x[self.project == p], self.y[self.project == p]]) for p in np.unique(self.project)
        }
        self._present: dict[int, set[tuple[int, int]]] = {p: {(int(x), int(y)) for x, y in t} for p, t in self._by_project.items()}
        self.window = SIZE + 2 * model.surround  # px a side of a window, and of the maps it predicts
        if model.surround:
            self.stride = "aligned"  # a window per tile; the manifest says so
        self._weight = kernel(self.window)
        self._windows: OrderedDict[tuple[int, Corner], Window] = OrderedDict()

    def _tile_image(self, project: int, x: int, y: int) -> NDArray[np.uint8] | None:
        row = self._row.get((project, x, y))
        if row is None:
            return None
        images, i = self._group_images(row)
        return self.decode(images[i])

    def _window_image(self, project: int, corner: Corner) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        """The picture under a window, and which pixels are a tile's own. Where the project has no tile the pixels are copied from the nearest tile, which the model finds less strange than
        black; a model that takes the map around a tile gets it black, as in a training image."""
        side = self.window
        left, top = corner
        canvas = np.zeros((side, side, 3), np.uint8)
        valid = np.zeros((side, side), np.bool_)
        for tx in range(left // SIZE, (left + side - 1) // SIZE + 1):
            for ty in range(top // SIZE, (top + side - 1) // SIZE + 1):
                image = self._tile_image(project, tx, ty)
                if image is None:
                    continue
                x0, y0 = max(left, tx * SIZE), max(top, ty * SIZE)
                x1, y1 = min(left + side, (tx + 1) * SIZE), min(top + side, (ty + 1) * SIZE)
                canvas[y0 - top : y1 - top, x0 - left : x1 - left] = image[y0 - ty * SIZE : y1 - ty * SIZE, x0 - tx * SIZE : x1 - tx * SIZE]
                valid[y0 - top : y1 - top, x0 - left : x1 - left] = True
        return (canvas, valid) if self.model.surround else (fill(canvas, valid), valid)

    def _predict_windows(self, needed: list[tuple[int, Corner]]) -> None:
        for start in range(0, len(needed), WINDOW_BATCH):
            chunk = needed[start : start + WINDOW_BATCH]
            made = [self._window_image(project, corner) for project, corner in chunk]
            prediction = tta.predict(self.model, np.stack([image for image, _ in made]), self.model.tta)
            names = self.model.channels
            for i, (key, (_, valid)) in enumerate(zip(chunk, made, strict=True)):
                self._windows[key] = (np.stack([prediction.channels[n][i] for n in names]), self._weight * valid)

    def _blend(self, project: int, x: int, y: int) -> NDArray[np.float32]:
        """The channels (C, S, S) of one tile with MARGIN px of its neighbours around it, S = SIZE + 2 * MARGIN: the weighted mean of the windows over them."""
        windows = [(corner, self._windows[(project, corner)]) for corner in corners(self._by_project[project], x, y, MARGIN, self.window, self._present[project])]
        side = SIZE + 2 * MARGIN
        left, top = x * SIZE - MARGIN, y * SIZE - MARGIN  # the padded square, in px of the project's picture
        channels = np.zeros((windows[0][1][0].shape[0], side, side), np.float32)
        total = np.zeros((side, side), np.float32)
        for corner, (c, weight) in windows:
            x0, y0 = max(left, corner[0]), max(top, corner[1])
            x1, y1 = min(left + side, corner[0] + self.window), min(top + side, corner[1] + self.window)
            if x1 <= x0 or y1 <= y0:
                continue
            rows, cols = slice(y0 - corner[1], y1 - corner[1]), slice(x0 - corner[0], x1 - corner[0])  # in the window
            here_rows, here_cols = slice(y0 - top, y1 - top), slice(x0 - left, x1 - left)  # in the padded square
            weights = weight[rows, cols]
            channels[:, here_rows, here_cols] += c[:, rows, cols] * weights
            total[here_rows, here_cols] += weights
        return (channels / np.maximum(total, 1e-12)).astype(np.float32)

    def _evict(self, project: int, x: int) -> None:
        """Forget the windows that end before tile column `x`: the tiles come in order of column, so nothing needs them again."""
        for key in [k for k in self._windows if k[0] != project or k[1][0] + self.window <= x * SIZE - MARGIN]:
            del self._windows[key]

    def _blended(self, tiles: list[tuple[int, int, int]]) -> list[NDArray[np.float32]]:
        """The `_blend` of each of `tiles` (project, x, y), in order of project and column; the windows they need are predicted first."""
        self._evict(tiles[0][0], tiles[0][1])
        self._predict_windows(
            sorted({(p, c) for p, x, y in tiles for c in corners(self._by_project[p], x, y, MARGIN, self.window, self._present[p])} - self._windows.keys())
        )
        return [self._blend(*t) for t in tiles]

    def batches(self, parts: list[tuple[int, int]], size: int) -> Iterator[Batch]:
        """Batches of `size` tiles over `parts` with their predictions (channels with MARGIN px around each tile); the windows are predicted when a tile first needs them."""
        for a, b in parts:
            for start in range(a, b, size):
                rows = np.arange(start, min(start + size, b))
                blended = self._blended([(int(self.project[r]), int(self.x[r]), int(self.y[r])) for r in self.order[rows]])
                channels = {n: np.stack([c[i] for c in blended]) for i, n in enumerate(self.model.channels)}
                yield Batch(a, rows, np.zeros((0, SIZE, SIZE, 3), np.uint8), Prediction(channels))

    def levels_of(self, tiles: list[tuple[int, int, int]], size: int = WINDOW_BATCH) -> Iterator[NDArray[np.uint8]]:
        """The stored channels (C, S, S) of each of `tiles` (project, x, y) as 4 bit levels, with MARGIN px of neighbours around the tile: what the polygons are made from, for the sweep of the
        watershed settings. The tiles have to come in order of project and column, so that windows no tile needs again can be forgotten; any tiles of the dataset will do, not only neighbours."""
        for start in range(0, len(tiles), size):
            for blended in self._blended(tiles[start : start + size]):
                yield to_levels(blended)
