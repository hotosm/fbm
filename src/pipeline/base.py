"""Types shared by the pipeline runner and its steps."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_bounds

GeoJSON = dict[str, Any]


@dataclass(frozen=True)
class TileMeta:
    """Per-tile context a step may need besides the image and labels (e.g. to map lon/lat to pixels)."""

    index: int
    tile_id: str  # grid position; not unique, overlapping projects can share one
    project_id: int
    west: float
    south: float
    east: float
    north: float
    width: int
    height: int

    @property
    def transform(self) -> "rasterio.Affine":
        """Pixel -> lon/lat (CRS84) affine for this tile."""
        return from_bounds(self.west, self.south, self.east, self.north, self.width, self.height)


@dataclass(frozen=True)
class StepResult:
    geojson: GeoJSON
    confidence: float
    drop: bool = False
    info: dict[str, Any] = field(default_factory=dict)  # extra per-tile values, written to results.csv as JSON


# A step gets the RGB image (HWC uint8), the current labels and the tile metadata.
Step = Callable[[np.ndarray, GeoJSON, TileMeta], StepResult]
