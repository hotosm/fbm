"""Move the labels of a few projects onto their imagery, each by its own constant translation (`SHIFTS`).

A project's labels can sit a constant distance from the buildings in the imagery. Models trained on other projects see the same offset:
against every prediction set tried, the labels of v1.0 need another `SHIFTS[project]` for the best overlap. One translation is applied
to all of a project rather than one per tile (a tile with few buildings measures a noisy shift). `measure` finds it: the overlap of the
labels with a model's buildings is summed over every tile of the project, for every shift in a window of up to `SEARCH_PX` in both
directions at once, and the shift is the one with the best IoU of the sums. `python -m pipeline.steps.global_shift <dataset> [project]`
prints it for several prediction sets.

  15857  San Antonio de Prado, Colombia: 4.5 px north (the IoU is flat between 4 and 5), IoU 0.62 -> 0.70, all models and tiles agree
  22842  Villa Ani Mi, Argentina: 2 px north, IoU 0.73 -> 0.77, 97% of the tiles gain and the models agree
  17288  BassaTown, Liberia: 3 px east, IoU 0.71 -> 0.75, but only 70% of the tiles gain

Projects that were measured and left alone: 17291 (WoodCamp, Liberia), where 2 px east gains only 0.017 IoU on 56% of the tiles.

This is not a per-tile step: labels are stored cut to their tile, so a building that crosses a tile border is several
pieces, and moving each piece alone would cut it off at one border and leave a gap at the other. `shift_project` joins the
pieces of a building (by `osm_id`), moves the whole building, and cuts it to the tiles of the project again. A building
that leaves the project's tiles is dropped: there is no imagery there.
"""

import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

import cv2
import numpy as np
import rasterio
import shapely
import shapely.affinity
from numpy.typing import NDArray
from shapely import wkb
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, Key
from pipeline.dataset import dataset, rasterise
from pipeline.layout import Piece, Tile, to_pieces
from pipeline.predictions import PredictionSet
from pipeline.tile import SIZE, tile_bounds, tile_x, tile_y

SHIFTS: dict[int, tuple[float, float]] = {  # project -> (east, north) in pixels of the z19 tiles, about 0.6 m each
    15857: (0.0, 4.5),
    22842: (0.0, 2.0),
    17288: (3.0, 0.0),
}
MEASURE_SETS = ("v0.3-vitl16", "v0.4.1-lr-wide", "v0.3-vitb16", "unet-efficientnet")  # the models agree on the shift within a pixel
SEARCH_PX = 20  # how far `measure` looks in each direction


def _degrees(shift_px: tuple[float, float], x: int, y: int) -> tuple[float, float]:
    """A shift in pixels (east, north) as degrees at tile (x, y)."""
    west, south, east, north = tile_bounds(x, y)
    return shift_px[0] * (east - west) / SIZE, shift_px[1] * (north - south) / SIZE


def _area(piece: Piece) -> float:
    geometry: BaseGeometry = wkb.loads(piece["geometry"])
    return geometry.area


def shift_project(tiles: Mapping[Key, Sequence[Piece]], shift_px: tuple[float, float]) -> dict[Key, list[Piece]]:
    """The stored pieces of the tiles of one project (key -> its pieces) with every building moved by `shift_px`. Each building
    takes the pixel size of the tile that holds most of it; the result has an entry for every tile, empty if nothing is left."""
    pieces: dict[int, list[tuple[Key, Piece]]] = defaultdict(list)
    for key, labels in tiles.items():
        for piece in labels:
            pieces[piece["osm_id"]].append((key, piece))
    out: dict[Key, list[Piece]] = {key: [] for key in tiles}
    project = next(iter(tiles))[0] if tiles else 0
    for osm_id, parts in pieces.items():
        home = max(parts, key=lambda kp: _area(kp[1]))[0]
        whole = shapely.union_all([wkb.loads(p["geometry"]) for _, p in parts])
        east, north = _degrees(shift_px, home[1], home[2])
        moved = shapely.affinity.translate(whole, east, north)
        west_x, south_y, east_x, north_y = moved.bounds
        for x in range(tile_x(west_x), tile_x(east_x) + 1):
            for y in range(tile_y(north_y), tile_y(south_y) + 1):
                if (project, x, y) in out:
                    out[(project, x, y)].extend(to_pieces([Building(osm_id, moved)], x, y))
    return out


def _surfaces(om: NDArray[np.bool_], pm: NDArray[np.bool_], k: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Overlap and union, in pixels, of the predictions `pm` with the labels `om` (padded by k px) moved by every shift of up to k px,
    at [dy + k, dx + k] for the labels moved dx px right and dy px down."""
    h, w = pm.shape
    # c[u, v] = overlap of pm with the window of om starting at row u, column v, which is the shift (dy, dx) = (k - u, k - v)
    overlap = np.rint(cv2.matchTemplate(om.astype(np.float32), pm.astype(np.float32), cv2.TM_CCORR))[::-1, ::-1]
    cum = np.pad(om.cumsum(0, dtype=np.int64).cumsum(1), ((1, 0), (1, 0)))
    labels = (cum[h:, w:] - cum[:-h, w:] - cum[h:, :-w] + cum[:-h, :-w])[::-1, ::-1]
    return overlap, (labels + int(pm.sum()) - overlap).astype(np.float64)


def measure(tiles: Iterable[Tile], predictions: PredictionSet, k: int = SEARCH_PX) -> NDArray[np.float64]:
    """The IoU of the project's labels with the buildings of `predictions` for every shift of up to `k` px, the overlap and the union
    summed over `tiles` first: [dy + k, dx + k] for the labels moved dx px right and dy px down."""
    overlap = np.zeros((2 * k + 1, 2 * k + 1))
    union = np.zeros_like(overlap)
    for tile in tiles:
        if not tile.buildings:
            continue
        meta = tile.meta
        om = rasterise(
            [b.geometry for b in tile.buildings],
            (meta.height + 2 * k, meta.width + 2 * k),
            meta.transform @ rasterio.Affine.translation(-k, -k),
        )
        o, u = _surfaces(om, predictions.mask(meta), k)
        overlap += o
        union += u
    return overlap / np.maximum(union, 1)


def best_shift(surface: NDArray[np.float64]) -> tuple[int, int]:
    """(east, north) in pixels of the best shift of a `measure` surface."""
    k = surface.shape[0] // 2
    dy, dx = np.unravel_index(np.argmax(surface), surface.shape)
    return int(dx) - k, -(int(dy) - k)


def main() -> None:
    ds = dataset(sys.argv[1] if len(sys.argv) > 1 else None)
    projects = [int(p) for p in sys.argv[2:]] or list(SHIFTS)
    all_projects = ds.keys.column("project_id").to_pylist()
    k = SEARCH_PX
    for project in projects:
        tiles = list(ds.tiles([i for i, p in enumerate(all_projects) if p == project]))
        print(f"project {project}, {len(tiles)} tiles")
        for name in MEASURE_SETS:
            surface = measure(tiles, PredictionSet(name, revision="main"))
            east, north = best_shift(surface)
            print(
                f"  {name:20} best shift east {east:+d} px, north {north:+d} px: IoU {surface[k, k]:.3f} -> {surface[k - north, k + east]:.3f}"
            )


if __name__ == "__main__":
    main()
