"""Browser runs (data/browser/TAG) against the server-side reference.

  maps TAG NAME     stacks the maps a browser run sent back into data/maps/NAME.npy, so `reference.py score NAME` scores them
  times TAG         the timings of a run
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "outputs/browser_poc/data"


def maps(tag: str, name: str) -> None:
    d = DATA / "browser" / tag / "maps"
    n = len(list(d.glob("*.bin")))
    np.save(DATA / "maps" / f"{name}.npy", np.stack([np.fromfile(d / f"{i}.bin", np.uint8).reshape(4, 512, 512) for i in range(n)]))
    print(f"{n} chips -> maps/{name}.npy")


def times(tag: str) -> None:
    d = DATA / "browser" / tag
    s = json.loads((d / "summary.json").read_text())
    srv = json.loads((d / "server.json").read_text())
    chips = s.pop("chips")
    out = {k: v for k, v in s.items() if k not in ("userAgent",)} | {"wall_s": srv["wall_s"]}
    for k in ("model_ms",):
        v = np.array([c[k] for c in chips if k in c])
        if len(v):
            out[k] = {"first": round(float(v[0])), "median": round(float(np.median(v[1:] if len(v) > 1 else v))), "p90": round(float(np.percentile(v, 90))), "max": round(float(v.max()))}
    print(json.dumps(out, indent=1))
    (d / "times.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("maps", "times"))
    ap.add_argument("tag")
    ap.add_argument("name", nargs="?")
    a = ap.parse_args()
    if a.cmd == "maps":
        maps(a.tag, a.name or a.tag)
    else:
        times(a.tag)


if __name__ == "__main__":
    main()
