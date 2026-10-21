"""The postprocessing after the model, from one place: `hotpost` (the Rust crate in rust/, built by uv sync) when it can be imported, else
its pure-Python mirror in this package. HOT_POSTPROCESS=python forces the Python.

    from hotpost_py import hotpost      # the module with the API of rust/hotpost.pyi
    hotpost.vectorise_maps(maps, x, y, z, flow, regularise)

The Python mirrors the Rust file by file and function by function, so the two can be read side by side:

    rust/src/lib.rs        hotpost_py/lib.py
    rust/src/python.rs     hotpost_py/python.py      the API (hotpost.pyi)
    rust/src/instances.rs  hotpost_py/instances.py   maps -> instance ids (bit-exact)
    rust/src/polygons.rs   hotpost_py/polygons.py    ids -> pixel-edge polygons, coverage simplification (exact)
    rust/src/regular.rs    hotpost_py/regular.py     regular outlines (boolean ops in GEOS, not i_overlay: equal to float precision)
    rust/src/vectorise.rs  hotpost_py/vectorise.py   -> lon/lat (or affine) WKB
    the geo crate          hotpost_py/geo.py         RDP simplify, minimum rotated rectangle, area as geo computes them
"""

import os
from importlib.metadata import PackageNotFoundError, version
from types import ModuleType

from hotpost_py import python as _python


def _load() -> tuple[ModuleType, str]:
    if os.environ.get("HOT_POSTPROCESS", "").lower() == "python":
        return _python, "python"
    try:
        import hotpost as rust
    except ImportError:
        return _python, "python"
    return rust, "rust"


hotpost, BACKEND = _load()


def describe() -> str:
    """What made the polygons, for the provenance of the files: `hotpost 0.2.0 (rust/)` or `hotpost_py (python mirror of rust/)`."""
    if BACKEND == "rust":
        try:
            return f"hotpost {version('hotpost')} (rust/)"
        except PackageNotFoundError:
            return "hotpost (rust/)"
    return "hotpost_py (python mirror of rust/)"
