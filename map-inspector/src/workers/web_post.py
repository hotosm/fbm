# Runs inside Pyodide (src/workers/pyodide.worker.ts). The repo's own Python postprocessing, copied unchanged into Pyodide's file system as
# the packages `inference` and `predictions` (with pipeline.tile for Z), turns one tile's model maps into the GeoJSON the server wrote
# before the Rust port: postprocess_vector.instance_map, then in lon/lat either regular.outlines (make-predictions' default) or the exact
# pixel-edge polygons (simplify_px 0, the same as the Rust port's). predictions.geo now calls the Rust (hotpost), which Pyodide has not
# got, so its Python (as it was before the port) is kept here.
import json
import time

import numpy as np
import shapely
from rasterio.features import shapes
from shapely.geometry import MultiPolygon, Polygon, shape

from inference import postprocess_vector
from pipeline.tile import Z
from predictions import regular

GRID = 512
MIN_HOLE_PX = 2.0  # geo.vectorise's default
_settings = None


def configure(settings_json):
    global _settings
    _settings = postprocess_vector.Settings(**{k.lower(): v for k, v in json.loads(settings_json).items()})


def _array(data, dtype, shape):
    return np.frombuffer(data.to_py() if hasattr(data, "to_py") else data, dtype).reshape(shape)


def _lonlat(coords, x, y):
    c = np.asarray(coords, np.float64)
    lon = (x + c[:, 0] / GRID) / 2**Z * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + c[:, 1] / GRID) / 2**Z))))
    return np.column_stack([lon, lat])


def _polygon(p, x, y):
    holes = [_lonlat(h.coords, x, y) for h in p.interiors if Polygon(h).area >= MIN_HOLE_PX]
    return Polygon(_lonlat(p.exterior.coords, x, y), holes)


def _features(labels, interior, x, y, regularise):
    """As geo.vectorise did before the Rust port: regular outlines or exact pixel polygons in lon/lat, scored by the mean interior."""
    t = time.perf_counter()
    n = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    sums = np.bincount(labels.ravel(), weights=interior.ravel().astype(np.float64), minlength=n + 1)
    parts = {}
    if n and regularise:
        for k, poly in regular.outlines(labels, regular.DEFAULT).items():
            poly = shapely.set_precision(poly, 1e-3)  # sub-pixel vertices that nearly touch would make the lon/lat polygon invalid
            parts[k] = [p for p in shapely.get_parts(poly) if p.geom_type == "Polygon" and not p.is_empty]
    elif n:
        for geometry, k in shapes(labels.astype(np.int32), mask=labels > 0):
            poly = shape(geometry)
            parts.setdefault(int(k), []).extend(p for p in getattr(poly, "geoms", [poly]) if p.geom_type == "Polygon" and not p.is_empty)
    feats = []
    for k in sorted(parts):
        ps = parts[k]
        if not ps:
            continue
        geometry = shapely.make_valid(MultiPolygon([_polygon(p, x, y) for p in ps]) if len(ps) > 1 else _polygon(ps[0], x, y))
        score = round(float(sums[k] / counts[k]), 3)
        feats.append({"type": "Feature", "properties": {"id": int(k), "score": score}, "geometry": json.loads(shapely.to_geojson(geometry))})
    return feats, (time.perf_counter() - t) * 1000


def full(maps_bytes, x, y, regularise):
    """uint8 maps [4, 512, 512] -> {instancesMs, polygonsMs, features}, regularised or exact pixel polygons."""
    maps = _array(maps_bytes, np.uint8, (4, GRID, GRID)).astype(np.float32) / 255
    t = time.perf_counter()
    labels = postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], _settings)
    instances_ms = (time.perf_counter() - t) * 1000
    feats, polygons_ms = _features(labels, maps[0], int(x), int(y), bool(regularise))
    return json.dumps({"instancesMs": instances_ms, "polygonsMs": polygons_ms, "features": feats})
