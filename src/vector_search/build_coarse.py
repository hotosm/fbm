"""Build the coarse copy of an index (PCA to 128 dimensions as int8): `python -m vector_search.build_coarse INDEX_DIR`."""

import sys
import time
from pathlib import Path

from vector_search.index import PatchIndex

if __name__ == "__main__":
    t = time.time()
    index = PatchIndex(Path(sys.argv[1]), device="cpu")
    index.build_coarse()
    print(f"coarse copy of {index.T * 1024} patches in {time.time() - t:.0f} s")
