"""Python mirror of rust/src/python.rs: the `hotpost` module's functions (rust/hotpost.pyi), same names, arguments and results."""

import numpy as np

from hotpost_py import instances, regular
from hotpost_py import vectorise as vec
from hotpost_py.lib import interior

Found = tuple[list[tuple[int, bytes, float, bool]], int, float]  # (instances, foreground_px, area_px)

_SCRATCH: instances.Scratch | None = None  # the step table, built once (Rust builds it per call: 65536 entries, cheap there)


def _scratch() -> instances.Scratch:
    global _SCRATCH
    if _SCRATCH is None:
        _SCRATCH = instances.Scratch()
    return _SCRATCH


def get(d: dict, key: str, default):
    return type(default)(d[key]) if key in d else default


def flow_settings(d: dict) -> instances.Settings:
    """instance settings from postprocess_vector.Settings as a dict (dataclasses.asdict)"""
    s = instances.Settings()
    return instances.Settings(**{k: get(d, k, getattr(s, k)) for k in ("footprint_interior", "footprint_border", "flow_steps", "flow_min_px", "min_instance_area")})


def regular_settings(d: dict) -> regular.Settings:
    """regular.Settings from a dict with its field names (the defaults for the ones left out)"""
    s = regular.Settings()
    keys = ("sigma", "up", "tolerance", "snap_deg", "chamfer", "corner", "max_move", "round_circ", "round_rect", "round_fit", "round_aspect", "round_n", "min_area")
    return regular.Settings(**{k: get(d, k, getattr(s, k)) for k in keys})


def found(v: vec.Vectorised) -> Found:
    return [(i.id, vec.wkb(i.geometry), i.score, i.border) for i in v.instances], v.foreground_px, v.area_px


def square(shape: tuple) -> tuple[int, int]:
    h, w = shape[-2], shape[-1]
    if h != w:
        raise ValueError(f"the maps must be square, not {h} x {w}")
    return h, w


def regular_defaults() -> dict:
    """The default regular.Settings, as a dict."""
    s = regular.Settings()
    return {k: getattr(s, k) for k in ("sigma", "tolerance", "snap_deg", "chamfer", "corner", "max_move", "round_circ", "round_rect", "round_fit", "round_aspect", "min_area", "up", "round_n")}


def vectorise_maps(maps: np.ndarray, x: int, y: int, z: int, flow: dict, regularise: dict | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """uint8 maps [4, H, W] (interior, perimeter, vector x, vector y; value / 255) of tile (x, y) at zoom z -> (instances, foreground_px,
    area_px), instances as (id, WKB in lon/lat, mean interior probability, touches the border)."""
    h, w = square(maps.shape)
    if maps.shape[0] != 4:
        raise ValueError("vectorise_maps takes the 4 maps of the vector watershed")
    m = np.ascontiguousarray(maps, np.uint8)
    reg = regular_settings(regularise) if regularise is not None else None
    labels = instances.instance_map(m, h, w, flow_settings(flow), _scratch())
    return found(vec.vectorise(labels, interior(m), h, w, x, y, z, simplify_px, min_hole_px, reg))


def vectorise_maps_affine(maps: np.ndarray, transform: tuple[float, float, float, float, float, float], flow: dict, regularise: dict | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """`vectorise_maps` georeferenced by an affine `transform` (a, b, c, d, e, f) as GDAL/rasterio; the WKB is in the transform's CRS."""
    h, w = square(maps.shape)
    if maps.shape[0] != 4:
        raise ValueError("vectorise_maps_affine takes the 4 maps of the vector watershed")
    a, b, c, d, e, f = (float(v) for v in transform)
    m = np.ascontiguousarray(maps, np.uint8)
    reg = regular_settings(regularise) if regularise is not None else None
    labels = instances.instance_map(m, h, w, flow_settings(flow), _scratch())
    return found(vec.vectorise_to(labels, interior(m), h, w, vec.Georef(affine=(a, b, c, d, e, f)), simplify_px, min_hole_px, reg))


def vectorise(labels: np.ndarray, score: np.ndarray, x: int, y: int, z: int, regularise: dict | None, simplify_px: float = 1.0, min_hole_px: float = 2.0) -> Found:
    """int32 instance ids [H, W] (0 = background) and float32 scores [H, W] of tile (x, y) at zoom z -> (instances, foreground_px, area_px)
    as `vectorise_maps`, for the models whose instances are found in Python."""
    h, w = square(labels.shape)
    reg = regular_settings(regularise) if regularise is not None else None
    labels = np.ascontiguousarray(labels, np.int32)
    return found(vec.vectorise(labels, np.ascontiguousarray(score, np.float32), h, w, x, y, z, simplify_px, min_hole_px, reg))


def instance_map(maps: np.ndarray, flow: dict) -> np.ndarray:
    """uint8 maps [4, H, W] -> int32 instance ids [H, W], identical to postprocess_vector.instance_map."""
    h, w = square(maps.shape)
    return instances.instance_map(np.ascontiguousarray(maps, np.uint8), h, w, flow_settings(flow), _scratch())


def outlines(labels: np.ndarray, regularise: dict | None = None) -> list[tuple[int, bytes]]:
    """int32 instance ids [H, W] -> [(id, WKB of its regular outline in pixel coordinates)], for comparing with predictions/regular.py."""
    h, w = square(labels.shape)
    s = regular_settings(regularise) if regularise is not None else regular.Settings()
    return [(k, vec.wkb(g)) for k, g in regular.outlines(np.ascontiguousarray(labels, np.int32), h, w, s)]
