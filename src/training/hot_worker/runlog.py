"""Log lines with the time since the run started, and the measurements of a run for later analysis."""

import json
import time
from pathlib import Path
from typing import Any


class RunLog:
    def __init__(self, out: Path) -> None:
        self.start = time.time()
        self.perf_file = out / "perf.jsonl"

    def elapsed(self) -> float:
        """Seconds since the run started."""
        return time.time() - self.start

    def __call__(self, *message: object) -> None:
        print(f"[{self.elapsed():7.0f}s]", *message, flush=True)

    def perf(self, **fields: Any) -> None:
        """Append one measurement to out/perf.jsonl: a window of training steps, an epoch, or the sweep."""
        with open(self.perf_file, "a") as f:
            f.write(json.dumps({"t": round(self.elapsed(), 1), **fields}) + "\n")
