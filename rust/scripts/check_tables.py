"""The Rust step table / gray conversion against numpy's float32 arithmetic for every uint8 input."""
import subprocess
import sys
import tempfile

import numpy as np

v = np.arange(256, dtype=np.uint8).astype(np.float32) / 255
d = v * 2 - 1
dx, dy = np.meshgrid(d, d, indexing="ij")
norm = np.maximum(np.hypot(dx, dy), 1e-6)
ref = np.stack([dx / norm, dy / norm], -1).reshape(-1, 2)
with tempfile.NamedTemporaryFile(suffix=".bin") as f:
    subprocess.run([sys.argv[1], "--table", f.name], check=True)
    got = np.fromfile(f.name, np.float32).reshape(-1, 2)
print("step table pairs differing:", int((got.view(np.uint32) != ref.view(np.uint32)).any(1).sum()), "of", len(ref))
