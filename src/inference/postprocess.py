"""Model maps -> building polygons, copied from dinov3-hot @ dee030e (torch-free).

`instance_separate` is `dinov3_hot.infer.instance_separate`, `vectorize_binary_mask` is
`dinov3_hot.postprocess.vectorize_binary_mask`. Defaults match `conf/experiments/v5s.yaml`.
"""

from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import shapely
import shapely.geometry as sgeom
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree
from skimage.feature import peak_local_max
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

MASK_THRESHOLD = 0.5
SEED_MIN_DISTANCE = 4
LARGE_BLOB_AREA_PX = 1500
H_MAXIMA_DEPTH = 0.2
MIN_AREA_M2 = 1.0
SIMPLIFY_M = 1.0
REGULARIZE_AREA_THRESHOLD = 0.55
REGULARIZE_OVERLAP_TOL_M2 = 1.0


def instance_separate(
    mask_prob: np.ndarray,
    distance: np.ndarray,
    mask_threshold: float = MASK_THRESHOLD,
    seed_min_distance: int = SEED_MIN_DISTANCE,
    large_blob_area_px: int = LARGE_BLOB_AREA_PX,
    h_maxima_depth: float = H_MAXIMA_DEPTH,
) -> np.ndarray:
    """Watershed instance labels. Foreground blobs up to `large_blob_area_px` seed on distance
    local maxima; bigger blobs seed on the distance h-maxima (prominence `h_maxima_depth`) so a
    single large roof yields one instance instead of one per spurious distance bump."""
    fg = mask_prob > mask_threshold
    if not fg.any():
        return np.zeros_like(fg, dtype=np.uint32)

    components, _ = ndimage.label(fg)
    is_large = np.bincount(components.ravel()) > large_blob_area_px
    is_large[0] = False
    large_mask = is_large[components]
    small_mask = fg & ~large_mask

    seeds = np.zeros_like(fg, dtype=bool)
    coords = peak_local_max(
        distance,
        min_distance=seed_min_distance,
        labels=small_mask.astype(np.uint8),
        exclude_border=False,
    )
    if len(coords):
        seeds[tuple(coords.T)] = True
    if large_mask.any():
        large_distance = distance.astype(np.float32, copy=True)
        large_distance[~large_mask] = float(large_distance[large_mask].min())
        seeds |= h_maxima(large_distance, h_maxima_depth).astype(bool) & large_mask

    markers, n_markers = ndimage.label(seeds)
    if n_markers == 0:
        return ndimage.label(fg)[0].astype(np.uint32)
    return watershed(-distance, markers=markers, mask=fg).astype(np.uint32)


def _ensure_valid_polygon(g: BaseGeometry) -> BaseGeometry:
    """DP simplify can emit self-intersecting polygons even with preserve_topology=True,
    which then throws TopologyException in downstream intersection ops. Repair via
    make_valid; if it splits into multiple parts, keep the largest by area."""
    if g.is_valid:
        return g
    fixed = shapely.make_valid(g)
    if fixed.geom_type == "Polygon":
        return fixed
    polys = [p for p in getattr(fixed, "geoms", []) if p.geom_type == "Polygon"]
    return max(polys, key=lambda p: p.area) if polys else g


def _dp_then_mbr_safe(
    geoms: list[BaseGeometry],
    simplify_m: float,
    area_threshold: float,
    overlap_tol_m2: float,
) -> list[BaseGeometry]:
    """DP-simplify each polygon, replace with its minimum rotated rectangle when the polygon
    is already near-rectangular and the swap doesn't add more than overlap_tol_m2 of new
    overlap with any neighbour. Operates in the CRS of the input geometries (metres)."""
    simplified = [_ensure_valid_polygon(g.simplify(simplify_m, preserve_topology=True)) for g in geoms]
    tree = STRtree(simplified)
    out: list[BaseGeometry] = []
    for i, s in enumerate(simplified):
        m = s.minimum_rotated_rectangle
        if not m.area or s.area / m.area <= area_threshold:
            out.append(s)
            continue
        bad = False
        for j in tree.query(m):
            if j == i:
                continue
            neighbour = simplified[j]
            if (
                m.intersects(neighbour)
                and not m.touches(neighbour)
                and m.intersection(neighbour).area - s.intersection(neighbour).area > overlap_tol_m2
            ):
                bad = True
                break
        out.append(s if bad else m)
    return out


def vectorize_binary_mask(
    mask: np.ndarray,
    transform: "rasterio.Affine",
    crs: Any,
    min_area_m2: float = MIN_AREA_M2,
    simplify_m: float = SIMPLIFY_M,
    regularize_area_threshold: float = REGULARIZE_AREA_THRESHOLD,
    regularize_overlap_tol_m2: float = REGULARIZE_OVERLAP_TOL_M2,
) -> gpd.GeoDataFrame:
    """Binary raster -> regularised polygons (metric DP+MBR in EPSG:3857); interior rings dropped."""
    polys = [
        sgeom.Polygon(sgeom.shape(g).exterior.coords)
        for g, v in shapes(mask, mask=mask > 0, transform=transform)
        if v > 0
    ]
    if not polys:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    gdf = gpd.GeoDataFrame(geometry=polys, crs=crs).to_crs(epsg=3857)
    gdf["geometry"] = _dp_then_mbr_safe(
        list(gdf.geometry),
        simplify_m=simplify_m,
        area_threshold=regularize_area_threshold,
        overlap_tol_m2=regularize_overlap_tol_m2,
    )
    if min_area_m2 > 0:
        gdf = gdf[gdf.geometry.area > min_area_m2].reset_index(drop=True)
    return gdf.to_crs(crs)


def maps_to_polygons(
    mask_prob: np.ndarray,
    distance: np.ndarray,
    transform: "rasterio.Affine",
    crs: Any,
    mask_threshold: float = MASK_THRESHOLD,
    seed_min_distance: int = SEED_MIN_DISTANCE,
    min_area_m2: float = MIN_AREA_M2,
) -> gpd.GeoDataFrame:
    """The full post-process from dinov3_hot.infer.predict_geotiff: watershed + vectorize."""
    labels = instance_separate(mask_prob, distance, mask_threshold=mask_threshold, seed_min_distance=seed_min_distance)
    return vectorize_binary_mask(labels, transform, crs, min_area_m2=min_area_m2)

