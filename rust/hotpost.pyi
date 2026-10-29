"""Building-footprint postprocessing in Rust (rust/src): model maps -> instance ids -> regular outlines -> lon/lat polygons.

Instances are (id, WKB in lon/lat (or the affine's CRS), mean score, touches the tile border). `flow` is postprocess_vector.Settings as a dict, `regularise` predictions.regular.Settings as a
dict (missing keys take the defaults), or None for the pixel outlines simplified by `simplify_px`.
"""

import numpy as np
import numpy.typing as npt

Found = tuple[list[tuple[int, bytes, float, bool]], int, float]  # (instances, foreground_px, area_px)

def vectorise_maps(maps: npt.NDArray[np.uint8], x: int, y: int, z: int, flow: dict[str, float], regularise: dict[str, float] | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """uint8 maps [4, H, W] (interior, perimeter, vector x, vector y; value / 255) -> instances, scored with the interior probability."""

def vectorise_maps_affine(maps: npt.NDArray[np.uint8], transform: tuple[float, float, float, float, float, float], flow: dict[str, float], regularise: dict[str, float] | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """`vectorise_maps` georeferenced by the GDAL/rasterio affine (a, b, c, d, e, f) of the map grid (x = a*col + b*row + c, y = d*col + e*row + f), WKB in its CRS."""

def vectorise(labels: npt.NDArray[np.int32], score: npt.NDArray[np.float32], x: int, y: int, z: int, regularise: dict[str, float] | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """int32 instance ids [H, W] and float32 scores [H, W] -> instances."""

def instance_map(maps: npt.NDArray[np.uint8], flow: dict[str, float]) -> npt.NDArray[np.int32]:
    """uint8 maps [4, H, W] -> instance ids [H, W], identical to postprocess_vector.instance_map."""

def outlines(labels: npt.NDArray[np.int32], regularise: dict[str, float] | None = None) -> list[tuple[int, bytes]]:
    """instance ids [H, W] -> (id, WKB of its regular outline in pixel coordinates)."""

def regular_defaults() -> dict[str, float]:
    """The default regular settings."""
