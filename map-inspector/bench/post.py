# Runs inside Pyodide. The repo's own postprocess_vector.py and regular.py (copied unchanged into the Pyodide file system next to this)
# turn a chip's model maps into building instances and regular polygons, then a GeoJSON FeatureCollection in lon/lat.
import json

import numpy as np
import shapely

import postprocess_vector
import regular

Z = 19


def lonlat(c, x, y, grid):  # as predictions.geo.lonlat
    c = np.asarray(c, np.float64)
    lon = (x + c[:, 0] / grid) / 2**Z * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (y + c[:, 1] / grid) / 2**Z))))
    return np.column_stack([lon, lat])


def process(maps_bytes, settings_json, tx, ty):
    import time

    s = postprocess_vector.Settings(**{k.lower(): v for k, v in json.loads(settings_json).items()})
    maps = np.frombuffer(maps_bytes.to_py() if hasattr(maps_bytes, "to_py") else maps_bytes, np.uint8).reshape(4, 512, 512).astype(np.float32) / 255
    t0 = time.perf_counter()
    labels = postprocess_vector.instance_map(maps[0], maps[1], maps[2:4], s)
    t1 = time.perf_counter()
    outl = regular.outlines(labels, regular.DEFAULT)
    wkbs, feats = [], []
    for k, g in outl.items():
        g = shapely.set_precision(g, 1e-3)
        if g.is_empty:
            continue
        wkbs.append([int(k), shapely.to_wkb(g, hex=True)])
        ll = shapely.transform(g, lambda c: lonlat(c, tx, ty, 512))
        score = float(maps[0][labels == k].mean())
        feats.append({"type": "Feature", "properties": {"id": int(k), "score": round(score, 3)}, "geometry": json.loads(shapely.to_geojson(shapely.make_valid(ll)))})
    t2 = time.perf_counter()
    geojson = json.dumps({"type": "FeatureCollection", "features": feats})
    return json.dumps({"instances_ms": (t1 - t0) * 1000, "polygons_ms": (t2 - t1) * 1000, "n": len(wkbs), "wkb": wkbs, "geojson": geojson}), labels.astype(np.int32).tobytes()
