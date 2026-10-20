"""Native Python timings per chip on maps/torch.npy: instance_map, regular.outlines, and rasterio shapes (the exact tracer's equivalent)."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from rasterio.features import shapes

from inference.postprocess_vector import Settings
from predictions import regular
from predictions.models.watersheds import Vector

DATA = Path(os.environ.get("HOT_WEB_DATA", ROOT / "outputs/browser_poc/data"))
ws = Vector(Settings.from_pairs([f"{k}={v}" for k, v in json.loads((DATA / "settings.json").read_text()).items()]))
maps = np.load(DATA / "maps/torch.npy", mmap_mode="r")
n = min(len(maps), int(sys.argv[1]) if len(sys.argv) > 1 else len(maps))
ti, to, ts = [], [], []
for i in range(n):
    m = np.asarray(maps[i]).astype(np.float32) / 255
    t0 = time.perf_counter(); lab = ws.instances(m); t1 = time.perf_counter()
    regular.outlines(lab, regular.DEFAULT); t2 = time.perf_counter()
    list(shapes(lab, mask=lab > 0)); t3 = time.perf_counter()
    ti.append((t1 - t0) * 1e3); to.append((t2 - t1) * 1e3); ts.append((t3 - t2) * 1e3)
print(json.dumps({"chips": n, "instances_ms_median": round(float(np.median(ti)), 2), "regular_outlines_ms_median": round(float(np.median(to)), 2),
                  "rasterio_shapes_ms_median": round(float(np.median(ts)), 2)}))
