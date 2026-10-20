# Runs inside Pyodide (src/workers/pyodide.worker.ts). The repo's own postprocessing, copied unchanged into Pyodide's file system as the
# packages `inference` and `predictions` (with pipeline.tile for Z), turns one tile's model maps into the GeoJSON the server would write:
# postprocess_vector.instance_map, then geo.vectorise in lon/lat: with regular.outlines (make-predictions' default), or else the exact
# pixel-edge polygons (simplify_px 0, the same as the Rust port's).
import json
import time

import numpy as np
import shapely

from inference import postprocess_vector
from predictions import geo, regular

GRID = 512
_settings = None


def configure(settings_json):
    global _settings
    _settings = postprocess_vector.Settings(**{k.lower(): v for k, v in json.loads(settings_json).items()})


def _array(data, dtype, shape):
    return np.frombuffer(data.to_py() if hasattr(data, "to_py") else data, dtype).reshape(shape)


def _features(labels, interior, x, y, regularise):
    t = time.perf_counter()
    vec = geo.vectorise(labels, interior, x, y, 0, regularise=regular.DEFAULT if regularise else None)
    ms = (time.perf_counter() - t) * 1000
    feats = [
        {"type": "Feature", "properties": {"id": k, "score": round(score, 3)}, "geometry": json.loads(shapely.to_geojson(shapely.from_wkb(wkb)))}
        for k, wkb, score, _ in vec.instances
    ]
    return feats, ms


def full(maps_bytes, x, y, regularise):
    """uint8 maps [4, 512, 512] -> {instancesMs, polygonsMs, features}, regularised or exact pixel polygons."""
    maps = _array(maps_bytes, np.uint8, (4, GRID, GRID)).astype(np.float32) / 255
    t = time.perf_counter()
    labels = postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], _settings)
    instances_ms = (time.perf_counter() - t) * 1000
    feats, polygons_ms = _features(labels, maps[0], int(x), int(y), bool(regularise))
    return json.dumps({"instancesMs": instances_ms, "polygonsMs": polygons_ms, "features": feats})


def outlines(labels_bytes, interior_bytes, x, y):
    """int32 instance ids [512, 512] (from the Rust port) and the uint8 interior map -> {polygonsMs, features}, regularised."""
    labels = _array(labels_bytes, np.int32, (GRID, GRID))
    interior = _array(interior_bytes, np.uint8, (GRID, GRID)).astype(np.float32) / 255
    feats, polygons_ms = _features(labels, interior, int(x), int(y), True)
    return json.dumps({"polygonsMs": polygons_ms, "features": feats})
