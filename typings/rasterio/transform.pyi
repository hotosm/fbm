"""Partial stubs for rasterio.transform."""

from affine import Affine

def from_bounds(west: float, south: float, east: float, north: float, width: int, height: int) -> Affine: ...
