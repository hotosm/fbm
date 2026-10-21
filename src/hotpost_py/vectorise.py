"""Python mirror of rust/src/vectorise.rs: label map -> the buildings of a tile in lon/lat: one (multi)polygon per instance, its mean score,
whether it touches the tile border, as WKB. The pixel -> world mapping is a `Georef`: an XYZ tile (lon/lat) or an affine.

(vectorise.rs's `geojson` is for the browser only and not mirrored.)
"""

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from hotpost_py import geo, regular
from hotpost_py.polygons import per_component, trace


@dataclass
class Instance:
    id: int
    geometry: MultiPolygon  # lon/lat (or the affine's CRS); one part is written as a Polygon
    score: float  # mean of `score` inside the instance
    border: bool  # touches the tile border


@dataclass
class Vectorised:
    instances: list = field(default_factory=list)
    foreground_px: int = 0  # pixels of the label map that belong to an instance
    area_px: float = 0.0  # area of the polygons, in the same pixels


def lonlat(px: np.ndarray, py: np.ndarray, x: int, y: int, z: int, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel (x right, y down) on a grid x grid tile (x, y) at zoom z -> lon/lat (web-mercator tile arithmetic, as pipeline.tile)."""
    n = float(1 << z)
    lon = (x + px / grid) / n * 360.0 - 180.0
    lat = np.arctan(np.sinh(math.pi * (1.0 - 2.0 * (y + py / grid) / n))) * (180.0 / math.pi)
    return lon, lat


@dataclass(frozen=True)
class Georef:
    """Where a pixel (x right, y down) of the h x w label map lies in the world: `tile` (x, y, z): lon/lat of that XYZ tile, the map
    spanning it (`lonlat` with grid = w); `affine` (a, b, c, d, e, f) as GDAL/rasterio: world x = a*col + b*row + c, y = d*col + e*row + f."""

    tile: tuple[int, int, int] | None = None
    affine: tuple[float, float, float, float, float, float] | None = None

    def map(self, px: np.ndarray, py: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
        if self.tile is not None:
            return lonlat(px, py, *self.tile, w)
        assert self.affine is not None
        a, b, c, d, e, f = self.affine
        return a * px + b * py + c, d * px + e * py + f


def vectorise(labels: np.ndarray, score: np.ndarray, h: int, w: int, x: int, y: int, z: int, simplify_px: float, min_hole_px: float, regularise: regular.Settings | None) -> Vectorised:
    """One polygon (or multipolygon) per instance of `labels` [h, w] (0 = background), in lon/lat of tile (x, y) at zoom z, holes under
    `min_hole_px` filled. With `regularise` the outlines are `regular.outlines`; without, the pixel outlines simplified by `simplify_px`
    (Douglas-Peucker; 0 keeps the exact pixel edges)."""
    return vectorise_to(labels, score, h, w, Georef(tile=(x, y, z)), simplify_px, min_hole_px, regularise)


def vectorise_to(labels: np.ndarray, score: np.ndarray, h: int, w: int, georef: Georef, simplify_px: float, min_hole_px: float, regularise: regular.Settings | None) -> Vectorised:
    """`vectorise` with any pixel -> world mapping. The snapping and repair stay in pixels; after mapping, make_valid if needed."""
    n = max(int(labels.max(initial=0)), 0)
    out = Vectorised()
    if n == 0:
        return out
    flat = labels.ravel()
    inside = flat > 0
    counts = np.bincount(flat[inside], minlength=n + 1)
    sums = np.bincount(flat[inside], weights=score.ravel()[inside].astype(np.float64), minlength=n + 1)  # added in raster order, as the Rust
    out.foreground_px = int(counts.sum())
    if regularise is not None:
        # sub-pixel vertices that nearly touch would make the lon/lat polygon invalid: to a 1e-3 px grid, then repaired
        shapes = [(k, regular.make_valid(round_(g, 1e3))) for k, g in regular.outlines(labels, h, w, regularise)]
    else:
        shapes = pixel_outlines(labels, h, w, simplify_px)
    for id_, g in shapes:
        parts = [p for p in g.geoms if len(p.exterior.coords) >= 4 and geo.polygon_area(p) > 0]
        if not parts:
            continue
        bb = geo.bounding_rect(MultiPolygon(parts))
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        for p in parts:
            out.area_px += geo.polygon_area(p)

        def to_lonlat(r) -> np.ndarray:
            c = np.asarray(r.coords, np.float64)
            lon, lat = georef.map(c[:, 0], c[:, 1], w)
            return np.column_stack([lon, lat])

        geometry = MultiPolygon([Polygon(to_lonlat(p.exterior), [to_lonlat(hl) for hl in p.interiors if geo.polygon_area(Polygon(hl)) >= min_hole_px]) for p in parts])
        if not geo.is_valid(geometry):
            geometry = regular.make_valid(geometry)
        # border: the same test as the Rust. Known difference: with regularise, the Rust's make_valid (i_overlay) always rebuilds the
        # rounded outline and moves edge vertices ~4e-8 px inwards, so a building on the tile edge can get border=False there. GEOS here
        # leaves a valid outline untouched, so it gets True, the intended result. Suggested Rust fix: a tolerance e = 1e-6 in vectorise_to's border test
        # (bb.min().x <= e || ... || bb.max().y >= h - e; the outline is on a 1e-3 px grid, so any e < 5e-4 is safe); mirror it here.
        out.instances.append(Instance(id_, geometry, float(sums[id_] / max(counts[id_], 1)), x0 <= 0 or y0 <= 0 or x1 >= w or y1 >= h))
    return out


def round_(g: MultiPolygon, f: float) -> MultiPolygon:
    """every coordinate to a 1 / f grid, halves away from zero (Rust's f64::round)"""

    def r(c: np.ndarray) -> np.ndarray:
        v = c * f
        t = np.trunc(v)
        return (t + np.where(np.abs(v - t) >= 0.5, np.sign(v), 0.0)) / f

    return shapely.transform(g, r)


def pixel_outlines(labels: np.ndarray, h: int, w: int, simplify_px: float) -> list[tuple[int, MultiPolygon]]:
    """label id -> its pixel-edge polygons (rasterio.features.shapes), each simplified by `simplify_px` if that keeps it valid"""
    t = trace(labels)
    by_label: dict[int, list] = {}
    for c, p in enumerate(per_component(t)):
        if c == 0 or not p or len(p[0]) < 4:
            continue
        poly = Polygon(p[0], p[1:])
        if simplify_px > 0:
            q = geo.simplify(poly, simplify_px)
            poly = q if geo.is_valid(q) and geo.polygon_area(q) > 0 else poly
        by_label.setdefault(t.comp_label[c], []).append(poly)
    return [(k, MultiPolygon(ps)) for k, ps in sorted(by_label.items())]


def wkb(g: MultiPolygon) -> bytes:
    """ISO WKB, little endian, 2D: a Polygon for one part, else a MultiPolygon"""
    return shapely.to_wkb(g.geoms[0] if len(g.geoms) == 1 else g, byte_order=1, output_dimension=2, flavor="iso")
