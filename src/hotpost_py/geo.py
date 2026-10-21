"""The parts of the `geo` crate (0.33) that rust/src uses, in Python: what `geo::Simplify`, `MinimumRotatedRect`, `Area` and `Validation`
do, ported so the numbers are the same, and the boolean ops (i_overlay in Rust) through shapely (GEOS): operands read with i_overlay's
even-odd rule (`even_odd`), results written in its ring order (`overlay_form`), so the same region comes out with the same rings up to
i_overlay's ~1e-8 px integer snapping.

Geometries are shapely MultiPolygons, as Rust's are geo MultiPolygons; a ring is a list of (x, y), closed (first == last).
"""

import math
import sys
from fractions import Fraction

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

EMPTY = MultiPolygon()


# -- Rust's float functions, as they come out of the compiler


def hypot(x: float, y: float) -> float:
    """libm's hypot, as Rust's f64::hypot (math.hypot rounds differently in about 1 in 6 cases)"""
    return float(np.hypot(x, y))


def _sincos():
    if sys.platform == "darwin":  # LLVM turns a sin and a cos of one angle into __sincos_stret, which differs from sin / cos in ~0.4 %
        import ctypes

        class SinCos(ctypes.Structure):
            _fields_ = [("sin", ctypes.c_double), ("cos", ctypes.c_double)]

        f = ctypes.CDLL(None).__sincos_stret
        f.restype, f.argtypes = SinCos, [ctypes.c_double]

        def sincos(x: float) -> tuple[float, float]:
            r = f(x)
            return r.sin, r.cos

        return sincos
    return lambda x: (math.sin(x), math.cos(x))  # glibc's sincos gives what its sin and cos give


sincos = _sincos()
sincos.__doc__ = "(sin x, cos x) as Rust computes x.sin() and x.cos() side by side"


# -- Area (geo::Area: the determinants of the ring shifted to its first point, summed in order)


def ring_signed_area(ring) -> float:
    c = np.asarray(ring, np.float64)
    if len(c) < 3 or not np.array_equal(c[0], c[-1]):
        return 0.0
    s = c - c[0]
    det = s[1:-1, 0] * s[2:, 1] - s[1:-1, 1] * s[2:, 0]
    return float(np.cumsum(det)[-1]) / 2 if len(det) else 0.0  # cumsum adds in order, as the Rust fold


def polygon_area(p: Polygon) -> float:
    """geo's Polygon::unsigned_area: |exterior| minus |each hole|"""
    if p.is_empty:
        return 0.0
    a = abs(ring_signed_area(p.exterior.coords))
    for h in p.interiors:
        a -= abs(ring_signed_area(h.coords))
    return abs(a)


def unsigned_area(g: BaseGeometry) -> float:
    if isinstance(g, Polygon):
        return polygon_area(g)
    a = 0.0
    for p in getattr(g, "geoms", []):
        a += polygon_area(p)
    return a


# -- Simplify (geo::Simplify: Ramer-Douglas-Peucker, a ring kept at >= 4 points)


def _segment_distances(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """geo_types line_segment_distance of each point of p [m, 2] to the segment a-b, the same arithmetic"""
    if a[0] == b[0] and a[1] == b[1]:
        return np.hypot(p[:, 0] - a[0], p[:, 1] - a[1])
    dx, dy = b[0] - a[0], b[1] - a[1]
    d2 = dx * dx + dy * dy
    r = ((p[:, 0] - a[0]) * dx + (p[:, 1] - a[1]) * dy) / d2
    s = ((a[1] - p[:, 1]) * dx - (a[0] - p[:, 0]) * dy) / d2
    out = np.abs(s) * hypot(dx, dy)
    out = np.where(r >= 1, np.hypot(p[:, 0] - b[0], p[:, 1] - b[1]), out)
    return np.where(r <= 0, np.hypot(p[:, 0] - a[0], p[:, 1] - a[1]), out)


def rdp(coords: list, epsilon: float, initial_min: int) -> list:
    """geo's rdp / compute_rdp: split at the farthest point (the last of equals) while it is > epsilon, with geo's quirk that the
    minimum number of points is checked against the length so far of the whole result. Depth first, left part first, as the recursion."""
    if epsilon <= 0:
        return list(coords)
    c = np.asarray(coords, np.float64)
    left = len(c)
    keep: list[int] = []
    todo = [(0, len(c) - 1)]
    while todo:
        lo, hi = todo.pop()
        if hi - lo + 1 <= 2:
            leaf = list(range(lo, hi + 1))
        else:
            d = _segment_distances(c[lo + 1 : hi], c[lo], c[hi])
            far = lo + 1 + len(d) - 1 - int(np.argmax(d[::-1]))
            if d[far - lo - 1] > epsilon:
                todo += [(far, hi), (lo, far)]
                continue
            if left - (hi - lo - 1) < initial_min:
                leaf = list(range(lo, hi + 1))
            else:
                left -= hi - lo - 1
                leaf = [lo, hi]
        keep += leaf[1:] if keep else leaf  # the parts share their ends
    return [tuple(map(float, c[i])) for i in keep]


def simplify(p: Polygon, epsilon: float) -> Polygon:
    """geo's Polygon::simplify: each ring by itself"""
    return Polygon(rdp(list(p.exterior.coords), epsilon, 4), [rdp(list(h.coords), epsilon, 4) for h in p.interiors])


# -- MinimumRotatedRect (geo: the quick hull, then for each hull edge the bounding box in its frame; the first smallest wins)


def orient2d(p, q, r) -> float:
    """the sign of geo's robust orient2d: > 0 counter-clockwise (in x, y), < 0 clockwise, 0 collinear"""
    v = (q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0])
    if abs(v) > 1e-9 * (abs(q[0] - p[0]) + abs(q[1] - p[1])) * (abs(r[0] - q[0]) + abs(r[1] - q[1])):
        return v
    f = [Fraction(c) for c in (*p, *q, *r)]  # near 0: exactly, as robust's adaptive arithmetic
    return float((f[2] - f[0]) * (f[5] - f[3]) - (f[3] - f[1]) * (f[4] - f[2]))


def convex_hull(coords: list) -> list:
    """geo's quick_hull, step for step (which points it keeps, collinear ones included, and their order): counter-clockwise, closed."""
    buf = [tuple(c) for c in coords]
    if len(buf) < 4:
        return _trivial_hull(buf)

    def take_first(lo: int, idx: int) -> tuple:  # swap_with_first_and_remove on buf[lo:]
        buf[lo], buf[lo + idx] = buf[lo + idx], buf[lo]
        return buf[lo]

    def partition(lo: int, hi: int, ccw_of: tuple[tuple, tuple]) -> int:  # partition_slice: buf[lo:split] are the points ccw of the line
        n = hi - lo
        if n == 0:
            return lo
        left, right = 0, n - 1
        while True:
            while left < n and orient2d(*ccw_of, buf[lo + left]) > 0:
                left += 1
            while right > 0 and not orient2d(*ccw_of, buf[lo + right]) > 0:
                right -= 1
            if left >= right:
                return lo + left
            buf[lo + left], buf[lo + right] = buf[lo + right], buf[lo + left]

    hull: list = []

    def hull_set(a: tuple, b: tuple, lo: int, hi: int) -> None:
        if hi == lo:
            return
        if hi - lo == 1:
            hull.append(buf[lo])
            return
        ox, oy = a[1] - b[1], b[0] - a[0]
        far, best = 0, None
        for i in range(lo, hi):  # max_by: the last of equals
            v = ox * (buf[i][0] - a[0]) + oy * (buf[i][1] - a[1])
            if best is None or v >= best:
                far, best = i - lo, v
        f = take_first(lo, far)
        split = partition(lo + 1, hi, (f, b))
        hull_set(f, b, lo + 1, split)
        hull.append(f)
        split = partition(lo + 1, hi, (a, f))
        hull_set(a, f, lo + 1, split)

    lo_i = hi_i = 0
    for i, p in enumerate(buf):  # least_and_greatest_index (lexicographic, the first of equals)
        if p < buf[lo_i]:
            lo_i = i
        if p > buf[hi_i]:
            hi_i = i
    least = take_first(0, lo_i)
    if hi_i == 0:
        hi_i = lo_i
    greatest = take_first(1, max(hi_i - 1, 0))
    split = partition(2, len(buf), (greatest, least))
    hull_set(greatest, least, 2, split)
    hull.append(greatest)
    split = partition(2, len(buf), (least, greatest))
    hull_set(least, greatest, 2, split)
    hull.append(least)
    return hull + hull[:1]


def _trivial_hull(pts: list) -> list:
    ls = sorted(pts)
    if len(ls) == 3 and orient2d(*ls) == 0:
        ls.pop(1)
    if len(ls) == 1:
        ls.append(ls[0])
    if ls and ls[0] != ls[-1]:
        ls.append(ls[0])
    if ring_signed_area(ls) < 0:
        ls.reverse()
    return ls


def minimum_rotated_rect(p: Polygon) -> list | None:
    """The corners [p1, p2, p3, p4, p1] of geo's minimum_rotated_rect of the exterior, or None"""
    hull = convex_hull(list(p.exterior.coords))
    if not hull:
        return None
    best, min_area = None, math.inf
    ref = hull[0]
    for a, b in zip(hull, hull[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = hypot(dx, dy)
        if norm == 0:
            continue
        ex, ey = dx / norm, dy / norm
        min_x = max_x = min_y = max_y = 0.0
        for q in hull[1 : len(hull) - 1]:
            tx, ty = q[0] - ref[0], q[1] - ref[1]
            x, y = tx * ex + ty * ey, -tx * ey + ty * ex
            min_x, max_x, min_y, max_y = min(min_x, x), max(max_x, x), min(min_y, y), max(max_y, y)
        area = (max_x - min_x) * (max_y - min_y)
        if area < min_area:
            min_area, best = area, (ex, ey, min_x, max_x, min_y, max_y)
    if best is None:
        return None
    ex, ey, min_x, max_x, min_y, max_y = best

    def to_world(x: float, y: float) -> tuple[float, float]:
        return (x * ex + y * -ey + ref[0], x * ey + y * ex + ref[1])

    c = [to_world(min_x, min_y), to_world(min_x, max_y), to_world(max_x, max_y), to_world(max_x, min_y)]
    return c + c[:1]


# -- Validation and the boolean ops (geo's BooleanOps = i_overlay, fill rule even-odd, in Rust; GEOS here)


def is_valid(g: BaseGeometry) -> bool:
    return bool(shapely.is_valid(g))


def polygonal(g: BaseGeometry) -> MultiPolygon:
    """The polygons of a shapely result as a MultiPolygon (lines and points of a collection dropped)"""
    parts, todo = [], [g]
    while todo:
        x = todo.pop()
        if isinstance(x, Polygon) and not x.is_empty:
            parts.append(x)
        elif isinstance(x, (MultiPolygon, GeometryCollection)):
            todo.extend(reversed(list(x.geoms)))
    return MultiPolygon(parts) if parts else EMPTY


def multi(g: BaseGeometry) -> MultiPolygon:
    return g if isinstance(g, MultiPolygon) else polygonal(g)


def even_odd(g: BaseGeometry) -> BaseGeometry:
    """The region i_overlay sees in a geometry (geo's BooleanOps use the fill rule even-odd): the geometry itself when valid, else the
    points inside an odd number of its rings, the xor of every ring (each ring's own self-crossings resolved by shapely.make_valid)"""
    if shapely.is_valid(g):
        return g
    rings = [r for p in multi_parts(g) for r in (p.exterior, *p.interiors)]
    region = EMPTY
    for r in rings:
        region = shapely.symmetric_difference(region, polygonal(shapely.make_valid(Polygon(r))))
    return polygonal(region)


def multi_parts(g: BaseGeometry) -> list:
    return list(g.geoms) if isinstance(g, MultiPolygon) else [g] if isinstance(g, Polygon) else list(polygonal(g).geoms)


def union(a: BaseGeometry, b: BaseGeometry) -> MultiPolygon:
    return overlay_form(shapely.union(even_odd(a), even_odd(b)))


def difference(a: BaseGeometry, b: BaseGeometry) -> MultiPolygon:
    return overlay_form(shapely.difference(even_odd(a), even_odd(b)))


def intersection(a: BaseGeometry, b: BaseGeometry) -> MultiPolygon:
    return overlay_form(shapely.intersection(even_odd(a), even_odd(b)))


def xor(a: BaseGeometry, b: BaseGeometry) -> MultiPolygon:
    return overlay_form(shapely.symmetric_difference(even_odd(a), even_odd(b)))


def overlay_form(g: BaseGeometry) -> MultiPolygon:
    """A boolean op's result as i_overlay writes it, so what comes after (RDP, "the largest part", the WKB) sees the same rings: no
    collinear vertices; exteriors counter-clockwise (shapely's is_ccw), starting at the vertex before the smallest (x, y) one; holes
    clockwise, starting at their smallest vertex; holes and parts ordered by their smallest vertex. (i_overlay also snaps the vertices to
    its integer grid, ~1e-8 px; that isn't mirrored.)"""

    def ring(coords, ccw: bool) -> list:
        r = [tuple(c) for c in coords[:-1]]
        i = 0
        while i < len(r) and len(r) > 2:  # drop collinear vertices; after a drop, look at the previous one again
            if orient2d(r[i - 1], r[i], r[(i + 1) % len(r)]) == 0:
                del r[i]
                i = max(i - 1, 0)
            else:
                i += 1
        area = ring_signed_area(r + r[:1])
        if area == 0:
            return []
        if (area > 0) != ccw:
            r.reverse()
        low = min(range(len(r)), key=lambda j: r[j])
        start = low - 1 if ccw else low
        r = r[start:] + r[:start]
        return r + r[:1]

    parts = []
    for p in polygonal(g).geoms:
        ext = ring(list(p.exterior.coords), True)
        if ext:
            holes = [h for h in (ring(list(h.coords), False) for h in p.interiors) if h]
            parts.append((ext, sorted(holes, key=min)))
    parts.sort(key=lambda q: min(q[0]))
    return MultiPolygon([Polygon(e, hs) for e, hs in parts]) if parts else EMPTY


def intersects(a: BaseGeometry, b: BaseGeometry) -> bool:
    return bool(shapely.intersects(even_odd(a), even_odd(b)))


def bounding_rect(g: BaseGeometry) -> tuple[float, float, float, float] | None:
    """(min x, min y, max x, max y), None when empty"""
    return None if g.is_empty else tuple(shapely.bounds(g))


def rects_intersect(a, b) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]
