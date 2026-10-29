"""Regular outlines for a label map: sub-pixel walls, simplified, edges snapped square to each building's axis; round huts stay round.

The pipeline runs the Rust port (rust/src/regular.rs, through predictions.geo); this is the reference it was ported from. `Settings` is what both take. The port has since
squared larger diagonal corners (`corner`), made near-circular huts circles (`round_aspect`) and also tries the walls' own axis when squaring; this reference ignores those.

The T5 recipe of outputs/watershed_regular (2026-10-15), with a stricter round guard:

1. Each instance's indicator is blurred (`sigma`), upsampled `up` times and the argmax against a 0.5 background taken. Its outlines are an exact sub-pixel coverage: touching
   neighbours share their wall vertices.
2. Round instances (circularity >= `round_circ` and area / minimum rotated rectangle <= `round_rect`; a disc scores 0.785 on that, a box 1) become a `round_n`-gon of
   their ellipse fit when it has IoU >= `round_fit` with the outline; else they are squared like the rest. The guard is strict, since on low-resolution imagery most
   small blobs are square buildings.
3. The rest: `shapely.coverage_simplify(tolerance)` (shared-edge aware Visvalingam-Whyatt), then every edge within `snap_deg` of the polygon's main axis or its perpendicular
   is made exactly parallel to it, runs of diagonal edges shorter than `chamfer` px at a corner are dropped (the corner squared), and corners are re-intersected. A snap that
   moves a corner more than `max_move` px, changes the area by > 15 % or the shape by > 30 % (symmetric difference) is not taken.
4. Overlaps are removed, round huts first (so a snapped wall can't cut into them), then larger first.

Lengths are px of a 512-px tile (about 0.15 m at z19) and scaled to the model's grid.
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal

import cv2
import numpy as np
import shapely
from numpy.typing import NDArray
from rasterio.features import shapes
from scipy import ndimage as ndi
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

REFERENCE_GRID = 512

Floats = NDArray[np.float64]
Wall = tuple[Literal["H"], float] | tuple[Literal["V"], float]  # ("H", y) or ("V", x): a snapped wall
Free = tuple[Literal["F"], Floats, Floats]  # ("F", start, end): an edge left as it was
Line = Wall | Free


@dataclass(frozen=True)
class Settings:
    sigma: float = 1.0
    up: int = 4
    tolerance: float = 6.0
    snap_deg: float = 25.0
    chamfer: float = 6.0
    corner: float = 0.35  # a diagonal corner is squared when the walls it cuts are lengthened by at most this share of their length
    max_move: float = 3.0
    round_circ: float = 0.85  # 0.8 / 0.86 made 8 % of the benchmark's buildings round, mostly square ones; this makes 2 %
    round_rect: float = 0.84
    round_fit: float = 0.9  # T5 used 0.85, which turned too many square-ish buildings into ellipses
    round_aspect: float = 0.8  # a round hut whose ellipse's minor / major axis is at least this becomes a circle
    round_n: int = 16
    min_area: float = 4.0  # px²: smaller pieces are dropped

    def scaled(self, grid: int) -> "Settings":
        f = grid / REFERENCE_GRID
        return replace(self, sigma=self.sigma * f, tolerance=self.tolerance * f, chamfer=self.chamfer * f, max_move=self.max_move * f, min_area=self.min_area * f * f)

    def describe(self) -> dict[str, float]:
        return asdict(self)


DEFAULT = Settings()


def outlines(labels: NDArray[np.generic], settings: Settings = DEFAULT) -> dict[int, BaseGeometry]:
    """Instance id -> its regular outline in pixel coordinates (x right, y down, like rasterio's). Instances that vanish are left out."""
    s = settings.scaled(labels.shape[0])
    cover = _cover(labels.astype(np.int32), s)
    ids = sorted(cover, key=lambda k: -cover[k].area)
    geoms = dict(zip(ids, _resolve([cover[k] for k in ids], s.min_area)))
    geoms = {k: g for k, g in geoms.items() if g is not None}
    huts = {k: e for k, g in geoms.items() if _is_round(g, s) and (e := _ellipse(g, s)) is not None}
    rest = [k for k in geoms if k not in huts]
    simple = _coverage_simplify([geoms[k] for k in rest], s.tolerance)
    squared = {k: shapely.union_all([_snap(p, s) for p in shapely.get_parts(g) if p.geom_type == "Polygon"]) for k, g in zip(rest, simple)}
    order = list(huts) + sorted(squared, key=lambda k: -squared[k].area)
    allg = {**huts, **squared}
    return {k: g for k, g in zip(order, _resolve([allg[k] for k in order], s.min_area)) if g is not None}


def _cover(labels: NDArray[np.int32], s: Settings) -> dict[int, BaseGeometry]:
    """Blurred, upsampled indicators, argmax against a 0.5 background, traced: an exact sub-pixel coverage."""
    if labels.max() == 0:
        return {}
    h, w = labels.shape[0], labels.shape[1]
    up = s.up
    best = np.full((h * up, w * up), 0.5, np.float32)
    arg = np.zeros((h * up, w * up), np.int32)
    pad = int(math.ceil(3 * s.sigma)) + 2
    for k, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, h)
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, w)
        m = (labels[r0:r1, c0:c1] == k).astype(np.float32)
        soft = ndi.gaussian_filter(m, s.sigma) if s.sigma > 0 else m
        hh, ww = m.shape
        ys = (np.arange(hh * up, dtype=np.float64) + 0.5) / up - 0.5  # pixel-centre aligned bilinear upsampling
        xs = (np.arange(ww * up, dtype=np.float64) + 0.5) / up - 0.5
        v = ndi.map_coordinates(soft, np.meshgrid(ys, xs, indexing="ij"), order=1, mode="nearest")
        b = best[r0 * up : r1 * up, c0 * up : c1 * up]
        a = arg[r0 * up : r1 * up, c0 * up : c1 * up]
        win = v > b
        b[win] = v[win]
        a[win] = k
    found: dict[int, list[BaseGeometry]] = {}
    for geometry, value in shapes(arg, mask=arg > 0):
        found.setdefault(int(value), []).append(shapely.affinity.scale(shape(geometry), 1 / up, 1 / up, origin=(0, 0)))
    return {k: shapely.union_all([p for p in ps if p.area >= 2 / up]) for k, ps in found.items()}


def _resolve(geoms: Sequence[BaseGeometry], min_area: float) -> list[BaseGeometry | None]:
    """Each geometry minus the ones placed before it, as its polygon parts >= min_area (None when nothing is left)."""
    placed: list[BaseGeometry] = []
    out: list[BaseGeometry | None] = []
    for g in geoms:
        g = shapely.make_valid(g)
        for h in placed:
            if g.intersects(h):
                g = g.difference(h)
        parts = [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type == "Polygon" and p.area >= min_area]
        if not parts:
            out.append(None)
            continue
        g = parts[0] if len(parts) == 1 else MultiPolygon(parts)
        placed.append(g)
        out.append(g)
    return out


def _coverage_simplify(geoms: list[BaseGeometry], tolerance: float) -> list[BaseGeometry]:
    if not geoms or tolerance <= 0:
        return geoms
    try:
        return list(shapely.coverage_simplify(np.array(geoms, dtype=object), tolerance, simplify_boundary=True))
    except shapely.errors.GEOSException:  # not a valid coverage after the overlap pass: one by one
        return [shapely.coverage_simplify(np.array([g], dtype=object), tolerance)[0] for g in geoms]


def _min_rect(g: BaseGeometry) -> BaseGeometry:
    with np.errstate(divide="ignore", invalid="ignore"):  # GEOS's oriented envelope trips numpy's float flags on every call; the rectangle is right
        return shapely.minimum_rotated_rectangle(g)


def _is_round(g: BaseGeometry, s: Settings) -> bool:
    if g.geom_type != "Polygon" or g.area < s.min_area:
        return False
    q = shapely.simplify(g, 0.3 * s.up / 4)  # the 1/up px staircase of the cover outline inflates the perimeter
    circularity = 4 * math.pi * q.area / max(q.length, 1e-9) ** 2
    return circularity >= s.round_circ and g.area / max(_min_rect(g).area, 1e-9) <= s.round_rect


def _ellipse(g: BaseGeometry, s: Settings) -> Polygon | None:
    """The ellipse fit as a round_n-gon, if it fits the outline (IoU >= round_fit)."""
    if not isinstance(g, Polygon):
        return None
    pts = np.asarray(g.exterior.coords, np.float32)
    if len(pts) >= 6:
        (cx, cy), (w, h), angle = cv2.fitEllipse(pts)
        t = np.linspace(0, 2 * np.pi, s.round_n, endpoint=False)
        ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        e = Polygon(np.column_stack([w / 2 * np.cos(t), h / 2 * np.sin(t)]) @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy])
        if e.is_valid and e.area > 0 and e.intersection(g).area / e.union(g).area >= s.round_fit:
            return e
    return None


def _main_axis(p: Polygon) -> float:
    r = np.asarray(shapely.get_coordinates(_min_rect(p)))
    e = np.diff(r[:3], axis=0)
    i = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
    return math.atan2(e[i, 1], e[i, 0])


def _snap(p: Polygon, s: Settings) -> BaseGeometry:
    if p.area < s.min_area:
        return p
    ring = _snap_ring(np.asarray(p.exterior.coords)[:-1], _main_axis(p), s)
    if ring is None:
        return p
    q = Polygon(ring)
    if not q.is_valid:
        parts = [g for g in shapely.get_parts(shapely.make_valid(q)) if g.geom_type == "Polygon"]
        if not parts:
            return p
        q = max(parts, key=lambda g: g.area)
    q = shapely.simplify(q, 0.05)  # drop exactly collinear points
    if q.is_empty or abs(q.area - p.area) > 0.15 * p.area or q.symmetric_difference(p).area > 0.3 * p.area:
        return p
    if p.interiors:
        q = q.difference(shapely.union_all([Polygon(h) for h in p.interiors]))
    return q


def _snap_ring(c: Floats, axis: float, s: Settings, jog: float = 1.5) -> Floats | None:
    """An open ring (n, 2) with its near-axis edges made axis-parallel (H, V), the rest left free (F); None if it can't be done."""
    ca, sa = math.cos(-axis), math.sin(-axis)
    rot = np.array([[ca, -sa], [sa, ca]])
    p = c @ rot.T
    n = len(p)
    if n < 4:
        return None
    d = np.roll(p, -1, 0) - p
    length = np.hypot(d[:, 0], d[:, 1])
    theta = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    kind = np.where((theta < s.snap_deg) | (theta > 180 - s.snap_deg), 0, np.where(np.abs(theta - 90) < s.snap_deg, 1, 2))  # 0 H, 1 V, 2 free
    starts = [i for i in range(n) if kind[i] != kind[i - 1] or kind[i] == 2]
    if not starts:
        return None
    order = [(starts[0] + j) % n for j in range(n)]
    groups: list[list[int]] = []
    cur = [order[0]]
    for j in order[1:]:
        if kind[j] == kind[cur[-1]] and kind[j] != 2:
            cur.append(j)
        else:
            groups.append(cur)
            cur = [j]
    groups.append(cur)
    lines: list[Line] = []
    for g in groups:
        a, b = p[g], p[[(j + 1) % n for j in g]]
        w = length[g] + 1e-9
        if kind[g[0]] == 0:
            lines.append(("H", float(np.sum(w * (a[:, 1] + b[:, 1]) / 2) / w.sum())))
        elif kind[g[0]] == 1:
            lines.append(("V", float(np.sum(w * (a[:, 0] + b[:, 0]) / 2) / w.sum())))
        else:
            lines.append(("F", a[0], b[-1]))
    origin = [p[g[0]] for g in groups]
    if s.chamfer > 0:
        lines, origin = _drop_chamfers(lines, origin, s.chamfer, jog)
    m = len(lines)
    if m < 3:
        return None
    pts: list[Floats] = []
    for j in range(m):
        l1, l2 = lines[j - 1], lines[j]
        q = _intersect(l1, l2)
        o = origin[j]
        if q is None or np.hypot(*(q - o)) > s.max_move:
            q = o.copy()  # keep the point, on the snapped line(s) where it has one
            for line in (l1, l2):
                if line[0] == "H":
                    q[1] = line[1]
                elif line[0] == "V":
                    q[0] = line[1]
        pts.append(q)
    return np.array(pts) @ rot


def _drop_chamfers(lines: list[Line], origin: list[Floats], chamfer: float, jog: float) -> tuple[list[Line], list[Floats]]:
    """Drop short runs of free edges between an H and a V line (the corner becomes square), and short runs between two parallel lines less than `jog` apart (merged)."""

    def free_length(line: Line) -> float:
        if line[0] != "F":
            return 0.0
        return float(np.hypot(*(line[2] - line[1])))

    changed = True
    while changed and len(lines) > 4:
        changed = False
        m = len(lines)
        for j in range(m):
            if lines[j][0] == "F" or lines[(j + 1) % m][0] != "F":
                continue
            run: list[int] = []
            k = (j + 1) % m
            while lines[k][0] == "F" and len(run) < m:
                run.append(k)
                k = (k + 1) % m
            if k == j and len(run) >= m - 1:
                break
            if sum(free_length(lines[r]) for r in run) >= chamfer:
                continue
            a, b = lines[j], lines[k]
            if a[0] == "F" or b[0] == "F":  # the runs between them are free edges, they are not
                continue
            replace: Wall | None
            if a[0] != b[0]:
                drop, replace = set(run), None
            elif abs(a[1] - b[1]) < jog:
                drop = set(run) | {k}
                replace = ("H", (a[1] + b[1]) / 2) if a[0] == "H" else ("V", (a[1] + b[1]) / 2)
            else:
                continue
            if len(lines) - len(drop) < 4:
                continue
            if replace:
                lines[j] = replace
            keep = [t for t in range(m) if t not in drop]
            lines, origin = [lines[t] for t in keep], [origin[t] for t in keep]
            changed = True
            break
    return lines, origin


def _intersect(l1: Line, l2: Line) -> Floats | None:
    def point_direction(line: Line) -> tuple[Floats, Floats]:
        if line[0] == "H":
            return np.array([0.0, line[1]]), np.array([1.0, 0.0])
        if line[0] == "V":
            return np.array([line[1], 0.0]), np.array([0.0, 1.0])
        return line[1], line[2] - line[1]

    p1, d1 = point_direction(l1)
    p2, d2 = point_direction(l2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    n1, n2 = np.hypot(*d1), np.hypot(*d2)
    if n1 == 0 or n2 == 0 or abs(den) / (n1 * n2) < math.sin(math.radians(20)):
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1
