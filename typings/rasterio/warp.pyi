"""Partial stubs for rasterio.warp: coordinate transforms of points (without z) and of GeoJSON-like geometries."""

from collections.abc import Mapping, Sequence
from typing import Any

from rasterio.crs import CRS

def transform(src_crs: CRS | str, dst_crs: CRS | str, xs: Sequence[float], ys: Sequence[float]) -> tuple[list[float], list[float]]: ...
def transform_geom(src_crs: CRS | str, dst_crs: CRS | str, geom: Mapping[str, Any]) -> dict[str, Any]: ...
