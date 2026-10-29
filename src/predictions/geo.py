"""Label map to polygons: the buildings a model found on a tile, as WKB in lon/lat like the labels of the dataset. The work is done by `hotpost` (rust/)."""

from dataclasses import asdict
from typing import NamedTuple

import hotpost
import numpy as np
from numpy.typing import NDArray

from inference import postprocess_vector
from pipeline.tile import Z
from predictions import regular


class Vectorised(NamedTuple):
    instances: list[tuple[int, bytes, float, bool]]  # (instance id, WKB, mean score, touches the tile border)
    foreground_px: int  # pixels of the label map that belong to an instance
    area_px: float  # area of the polygons, in the same pixels


EMPTY = Vectorised([], 0, 0.0)


def lonlat(coords: NDArray[np.number], x: int, y: int, grid: int) -> NDArray[np.float64]:
    """Pixel coordinates on a grid x grid tile (y down) to lon/lat: lon is linear in x, latitude is the inverse of the web-mercator tile arithmetic of pipeline.tile."""
    c = np.asarray(coords, np.float64)
    lon = (x + c[:, 0] / grid) / 2**Z * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + c[:, 1] / grid) / 2**Z))))
    return np.column_stack([lon, lat])


def pixels(coords: NDArray[np.number], x: int, y: int, grid: int) -> NDArray[np.float64]:
    """Lon/lat to pixel coordinates on a grid x grid tile (y down); the inverse of `lonlat`."""
    c = np.asarray(coords, np.float64)
    tile_x = (c[:, 0] + 180) / 360 * 2**Z
    tile_y = (1 - np.arcsinh(np.tan(np.radians(c[:, 1]))) / np.pi) / 2 * 2**Z
    return np.column_stack([(tile_x - x) * grid, (tile_y - y) * grid])


def mercator(coords: NDArray[np.number]) -> NDArray[np.float64]:
    """Lon/lat to web mercator metres (EPSG:3857), what polymetrics measures in."""
    c = np.asarray(coords, np.float64)
    return np.column_stack([6378137.0 * np.radians(c[:, 0]), 6378137.0 * np.log(np.tan(np.pi / 4 + np.radians(c[:, 1]) / 2))])


def _settings(regularise: regular.Settings | None) -> dict[str, float] | None:
    return asdict(regularise) if regularise is not None else None


def vectorise(labels: NDArray[np.integer], score: NDArray[np.floating], x: int, y: int, simplify_px: float, min_hole_px: float = 2.0, regularise: regular.Settings | None = None) -> Vectorised:
    """One polygon (or multipolygon) per instance of `labels` (0 = background), simplified by `simplify_px` pixels (1 px removes the staircase of a pixel outline), holes
    under `min_hole_px` pixels filled, in lon/lat of tile (x, y). The mean of `score` inside the instance is its score.
    With `regularise`, the outlines are regular instead (squared walls, round huts, no overlaps) and `simplify_px` is not used. Runs in `hotpost`."""
    int_labels = np.ascontiguousarray(labels, np.int32)
    found, foreground, area = hotpost.vectorise(int_labels, np.ascontiguousarray(score, np.float32), x, y, Z, _settings(regularise), simplify_px, min_hole_px)
    return Vectorised(found, foreground, area)


def vectorise_maps(maps: NDArray[np.uint8], x: int, y: int, flow: postprocess_vector.Settings, simplify_px: float, regularise: regular.Settings | None = None) -> Vectorised:
    """`vectorise` of the instances `postprocess_vector.instance_map` finds in uint8 maps [4, grid, grid] (value / 255), scored with the interior probability: the whole
    step after the model in `hotpost`, without the float maps in between."""
    found, foreground, area = hotpost.vectorise_maps(np.ascontiguousarray(maps, np.uint8), x, y, Z, asdict(flow), _settings(regularise), simplify_px)
    return Vectorised(found, foreground, area)
