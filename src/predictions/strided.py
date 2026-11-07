"""Predictions on strided windows, merged back into the tiles: what `generate-predictions` does.

The model sees windows of SIZE px that overlap, laid over each project's tiles as one picture (the tiles of every split, side by side), and the maps of a
tile are the blend of the maps of the windows that cover it, each pixel weighted by a Gaussian over the window (a pixel near a window's edge counts almost
nothing: the next window has it nearer the middle) so what is stored is as if the model had seen the tile with its neighbours around it. The files are the
same as for plain tiles: one row per tile, with the blended channels and the polygons that the watershed makes from the blended maps. There are no seams at tile
borders, and a building cut by the border is found from both sides.

The buildings are found on the blended maps of the tile and MARGIN px around it, taken from its neighbours, and cut to the tile (`geo.vectorise(margin=)`): a building across a tile's
edge is the same shape from both tiles, and its two pieces meet exactly at the edge. A building that reaches further out than MARGIN is cut by the map's edge, on the far side.

Where the project has no tile (a gap between validated tasks, the edge of the project), the window is filled with the nearest pixels of a tile that is there, which the
model finds less strange than black, and those pixels get weight 0, so they say nothing about the tiles they were copied for.

A window is predicted once: its maps are kept while tiles next to it still need them. The blend needs maps that are linear in the pixels (probabilities, a vector field) and
a model whose `Prediction.work` is (B, ..., S, S) uint8 with S a multiple of SIZE.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from pipeline.layout import Dataset
from predictions import tta
from predictions.format import SIZE
from predictions.model import Prediction, PredictionModel
from predictions.tiles import Batch, TileStream

STRIDE = 170  # px between windows of SIZE: two thirds, as in dinov3-hot
MARGIN = 64  # px (of SIZE) around a tile whose maps are blended too, for the buildings that cross its edge
SIGMA = 0.125  # of the window: the Gaussian that weights a window's pixels
WINDOW_BATCH = 16  # windows per model call

type Corner = tuple[int, int]  # (x, y) of a window in px of the project's picture, in steps of STRIDE from the project's first tile
type Maps = tuple[
    NDArray[np.float32], NDArray[np.uint8], NDArray[np.float32]
]  # a window's channels (C, SIZE, SIZE), work (..., S, S) and weights (SIZE, SIZE)


def kernel(size: int = SIZE, sigma: float = SIGMA) -> NDArray[np.float32]:
    """The weight of the pixels of a window: 1 in the middle, nearly 0 at the edge."""
    w = np.exp(-0.5 * ((np.arange(size) - (size - 1) / 2) / (sigma * size)) ** 2)
    return np.outer(w, w).astype(np.float32)


def corners(project_tiles: NDArray[np.int64], x: int, y: int, margin: int = 0) -> list[Corner]:
    """The windows that touch tile (x, y) of a project and `margin` px around it, as steps of `STRIDE` from the project's first tile column and row, less half a window."""
    origin = (int(project_tiles[:, 0].min()) * SIZE - SIZE // 2, int(project_tiles[:, 1].min()) * SIZE - SIZE // 2)
    out: list[Corner] = []
    spans: list[list[int]] = []
    for tile, start in zip((x, y), origin, strict=True):
        low = -((start - (tile * SIZE - margin - SIZE + 1)) // STRIDE)  # ceil: the first window with a pixel in the tile
        high = (tile * SIZE + SIZE + margin - 1 - start) // STRIDE  # floor: the last
        spans.append([start + k * STRIDE for k in range(low, high + 1)])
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
        self._weight = kernel()
        self._windows: OrderedDict[tuple[int, Corner], Maps] = OrderedDict()

    def _tile_image(self, project: int, x: int, y: int) -> NDArray[np.uint8] | None:
        row = self._row.get((project, x, y))
        if row is None:
            return None
        images, i = self._group_images(row)
        return self.decode(images[i])

    def _window_image(self, project: int, corner: Corner) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        """The picture under a window, with the pixels of missing tiles filled in, and which pixels are a tile's own."""
        canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
        valid = np.zeros((SIZE, SIZE), np.bool_)
        for tx in range(corner[0] // SIZE, (corner[0] + SIZE - 1) // SIZE + 1):
            for ty in range(corner[1] // SIZE, (corner[1] + SIZE - 1) // SIZE + 1):
                image = self._tile_image(project, tx, ty)
                if image is None:
                    continue
                x0, y0 = max(corner[0], tx * SIZE), max(corner[1], ty * SIZE)
                x1, y1 = min(corner[0] + SIZE, (tx + 1) * SIZE), min(corner[1] + SIZE, (ty + 1) * SIZE)
                canvas[y0 - corner[1] : y1 - corner[1], x0 - corner[0] : x1 - corner[0]] = image[
                    y0 - ty * SIZE : y1 - ty * SIZE, x0 - tx * SIZE : x1 - tx * SIZE
                ]
                valid[y0 - corner[1] : y1 - corner[1], x0 - corner[0] : x1 - corner[0]] = True
        return fill(canvas, valid), valid

    def _predict_windows(self, needed: list[tuple[int, Corner]]) -> None:
        for start in range(0, len(needed), WINDOW_BATCH):
            chunk = needed[start : start + WINDOW_BATCH]
            made = [self._window_image(project, corner) for project, corner in chunk]
            prediction = tta.predict(self.model, np.stack([image for image, _ in made]), self.model.tta)
            names = self.model.channels
            for i, (key, (_, valid)) in enumerate(zip(chunk, made, strict=True)):
                self._windows[key] = (np.stack([prediction.channels[n][i] for n in names]), prediction.work[i], self._weight * valid)

    def _blend(self, project: int, x: int, y: int) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        """The channels (C, SIZE, SIZE) of one tile and its work (..., S, S) with MARGIN px of its neighbours around it: the weighted mean of the windows over them."""
        windows = [(corner, self._windows[(project, corner)]) for corner in corners(self._by_project[project], x, y, MARGIN)]
        scale = windows[0][1][1].shape[-1] // SIZE
        side = SIZE + 2 * MARGIN
        left, top = x * SIZE - MARGIN, y * SIZE - MARGIN  # the padded square, in px of the project's picture
        channels = np.zeros((windows[0][1][0].shape[0], side, side), np.float32)
        work = np.zeros((*windows[0][1][1].shape[:-2], side * scale, side * scale), np.float32)
        total = np.zeros((side, side), np.float32)
        for corner, (c, w, weight) in windows:
            x0, y0 = max(left, corner[0]), max(top, corner[1])
            x1, y1 = min(left + side, corner[0] + SIZE), min(top + side, corner[1] + SIZE)
            if x1 <= x0 or y1 <= y0:
                continue
            rows, cols = slice(y0 - corner[1], y1 - corner[1]), slice(x0 - corner[0], x1 - corner[0])  # in the window
            here_rows, here_cols = slice(y0 - top, y1 - top), slice(x0 - left, x1 - left)  # in the padded square
            weights = weight[rows, cols]
            channels[:, here_rows, here_cols] += c[:, rows, cols] * weights
            total[here_rows, here_cols] += weights
            work[..., here_rows.start * scale : here_rows.stop * scale, here_cols.start * scale : here_cols.stop * scale] += w[
                ..., rows.start * scale : rows.stop * scale, cols.start * scale : cols.stop * scale
            ] * np.repeat(np.repeat(weights, scale, 0), scale, 1)
        total = np.maximum(total, 1e-12)
        big_total = np.repeat(np.repeat(total, scale, 0), scale, 1)
        tile = slice(MARGIN, MARGIN + SIZE)
        return (channels / total)[:, tile, tile].astype(np.float32), np.clip(np.rint(work / big_total), 0, 255).astype(np.uint8)

    def _evict(self, project: int, x: int) -> None:
        """Forget the windows that end before tile column `x`: the tiles come in order of column, so nothing needs them again."""
        for key in [k for k in self._windows if k[0] != project or k[1][0] + SIZE <= x * SIZE - MARGIN]:
            del self._windows[key]

    def _blended(self, tiles: list[tuple[int, int, int]]) -> list[tuple[NDArray[np.float32], NDArray[np.uint8]]]:
        """The `_blend` of each of `tiles` (project, x, y), in order of project and column; the windows they need are predicted first."""
        self._evict(tiles[0][0], tiles[0][1])
        self._predict_windows(
            sorted({(p, c) for p, x, y in tiles for c in corners(self._by_project[p], x, y, MARGIN)} - self._windows.keys())
        )
        return [self._blend(*t) for t in tiles]

    def batches(self, parts: list[tuple[int, int]], size: int) -> Iterator[Batch]:
        """Batches of `size` tiles over `parts` with their predictions; the windows are predicted when a tile first needs them."""
        for a, b in parts:
            for start in range(a, b, size):
                rows = np.arange(start, min(start + size, b))
                blended = self._blended([(int(self.project[r]), int(self.x[r]), int(self.y[r])) for r in self.order[rows]])
                channels = {n: np.stack([c[i] for c, _ in blended]) for i, n in enumerate(self.model.channels)}
                yield Batch(a, rows, np.zeros((0, SIZE, SIZE, 3), np.uint8), Prediction(channels, np.stack([w for _, w in blended])))

    def work_of(self, tiles: list[tuple[int, int, int]], size: int = WINDOW_BATCH) -> Iterator[NDArray[np.uint8]]:
        """The work maps (..., S, S) of each of `tiles` (project, x, y), with MARGIN px of neighbours around the tile, for the sweep of the watershed settings. The
        tiles have to come in order of project and column, so that windows no tile needs again can be forgotten; any tiles of the dataset will do, not only
        neighbours."""
        for start in range(0, len(tiles), size):
            for _, work in self._blended(tiles[start : start + size]):
                yield work
