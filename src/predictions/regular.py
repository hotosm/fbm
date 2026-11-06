"""Regular outlines for a label map: sub-pixel walls, simplified, edges snapped square to each building's axis; round huts
stay round. OpenCV, rasterio and Shapely; the same code as fAIr-models' lundai_dinov3s_buildings/outlines.py.

1. Each instance's indicator is blurred (`sigma`), upsampled `up` times and the argmax against a 0.5 background taken: an
   exact sub-pixel coverage whose touching neighbours share their walls. Pieces under `min_area` are dropped.
2. Round instances (circularity >= `round_circ` and area / minimum rotated rectangle <= `round_rect`) become a `round_n`-gon
   of the ellipse with their second moments when it has IoU >= `round_fit` with the outline, the circle of its area when its
   minor / major axis is >= `round_aspect`; else they are squared like the rest.
3. The rest: `shapely.coverage_simplify(tolerance)`, then every edge within `snap_deg` of the polygon's axis (the minimum
   rotated rectangle's or the walls', whichever snap is nearer the polygon) or its perpendicular is made parallel to it,
   diagonal corners that are short (`chamfer`) or straight cuts (`corner`) are squared, and the corners re-intersected. A
   snap that moves a corner more than `max_move` px, changes the area by > 15 % or the shape by > 30 % is not taken.
4. Overlaps are removed, round huts first, then larger first.

Lengths are px of a 512 px tile's maps (about 0.15 m at z19) and `outlines` scales them to the label map's grid.
Coordinates are pixels, x right, y down.
"""

import math
from dataclasses import asdict, dataclass, replace
from typing import Literal, cast

import cv2
import numpy as np
import shapely
from affine import Affine
from numpy.typing import NDArray
from rasterio.features import shapes
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

REFERENCE_GRID = 512
Outline = tuple[int, BaseGeometry]  # (instance id, its (multi)polygon)
Floats = NDArray[np.float64]
Labels = NDArray[np.integer]
# a line of the snapped ring, in the axis' frame: ("H", y), ("V", x) or ("F", a, b) (free, through points a and b)
Wall = tuple[Literal["H"], float] | tuple[Literal["V"], float]
Free = tuple[Literal["F"], Floats, Floats]
Line = Wall | Free


@dataclass(frozen=True)
class Settings:
    """How the outlines are made regular. Lengths are px of the maps (a 512 px tile's maps, about 0.15 m at z19)."""

    sigma: float = 1.0  # blur of each instance before its sub-pixel outline is taken
    up: int = 4  # sub-pixels per pixel of that outline
    tolerance: float = 6.0  # of the coverage simplification (Visvalingam-Whyatt, area tolerance tolerance²)
    snap_deg: float = 25.0  # edges within this of the building's axis or its perpendicular are made parallel to it
    chamfer: float = 6.0  # diagonal edges at a corner shorter than this are dropped (the corner squared)
    corner: float = 0.35  # so are longer straight cuts when the walls need lengthening by at most this share to meet
    max_move: float = 3.0  # a corner that would move further keeps its place
    round_circ: float = 0.85  # round huts: circularity at least this
    round_rect: float = 0.84  # and area / minimum rotated rectangle at most this (a disc 0.785, a box 1)
    round_fit: float = 0.9  # become their moments' ellipse if it has at least this IoU with the outline
    round_aspect: float = 0.8  # and a circle when its minor / major axis is at least this
    round_n: int = 16  # vertices of an ellipse
    min_area: float = 4.0  # px²: smaller pieces are dropped

    def scaled(self, grid: int) -> "Settings":
        """The lengths (px of a 512 px tile's maps) scaled to a grid x grid label map."""
        f = grid / REFERENCE_GRID
        return replace(
            self,
            sigma=self.sigma * f,
            tolerance=self.tolerance * f,
            chamfer=self.chamfer * f,
            max_move=self.max_move * f,
            min_area=self.min_area * f * f,
        )

    def describe(self) -> dict[str, float]:
        return asdict(self)


DEFAULT = Settings()


def outlines(labels: Labels, settings: Settings = DEFAULT) -> list[Outline]:
    """Instance ids (grid, grid) -> regular outlines in pixels, the settings scaled to the grid (`regular_outlines` for
    unscaled ones)."""
    return regular_outlines(labels, settings.scaled(labels.shape[0]))


def regular_outlines(labels: Labels, s: Settings) -> list[Outline]:
    """Instance ids (H, W) -> regular outlines, ids of instances that vanish left out.

    1. Each instance's indicator is blurred, upsampled and the argmax against a 0.5 background taken: a sub-pixel
       coverage whose touching neighbours share their walls. Pieces under `min_area` are dropped.
    2. Round instances become an ellipse or a circle.
    3. The rest is simplified as one coverage, then each piece is squared to its axis (`snap`).
    4. Overlaps are removed, round huts first, then larger first.
    """
    pieces: dict[int, list[Polygon]] = {}
    for k, p in cover(labels, s):
        pieces.setdefault(k, []).append(p)
    ids = sorted(pieces, key=lambda k: (-sum(p.area for p in pieces[k]), k))
    huts: list[tuple[int, BaseGeometry]] = []
    for k in ids:
        if len(pieces[k]) == 1 and is_round(pieces[k][0], s) and (e := ellipse(pieces[k][0], s)) is not None:
            huts.append((k, e))
    round_ids = {k for k, _ in huts}
    rest = [(k, p) for k in ids if k not in round_ids for p in pieces[k]]
    simple = cast(list[Polygon], list(shapely.coverage_simplify([p for _, p in rest], s.tolerance))) if rest else []
    snapped: dict[int, list[BaseGeometry]] = {}
    for (k, _), p in zip(rest, simple, strict=True):
        snapped.setdefault(k, []).append(snap(p, s))
    squared = sorted(((k, shapely.union_all(gs)) for k, gs in snapped.items()), key=lambda kg: (-kg[1].area, kg[0]))
    out: list[Outline] = []
    placed: list[BaseGeometry] = []
    for k, g in huts + squared:
        g = shapely.make_valid(g)
        for q in placed:
            if g.intersects(q):
                g = g.difference(q)
        parts = [p for p in polygons(g) if p.area >= s.min_area]
        if parts:
            placed.append(MultiPolygon(parts))
            out.append((k, placed[-1]))
    return out


def cover(labels: Labels, s: Settings) -> list[tuple[int, Polygon]]:
    """The sub-pixel coverage: (id, piece) per 4-connected piece of at least max(2 / up, min_area) px²."""
    h, w = labels.shape
    up = max(s.up, 1)
    best = np.full((h * up, w * up), 0.5, np.float32)
    arg = np.zeros((h * up, w * up), np.int32)
    pad = math.ceil(3 * s.sigma) + 2
    ksize = 2 * int(4 * s.sigma + 0.5) + 1  # scipy.ndimage.gaussian_filter's
    rr, cc = np.nonzero(labels)
    kk = labels[rr, cc]
    n = int(labels.max(initial=0)) + 1
    lo_r, lo_c, hi_r, hi_c = np.full(n, h), np.full(n, w), np.zeros(n, int), np.zeros(n, int)
    for at, op, v in (
        (lo_r, np.minimum, rr),
        (lo_c, np.minimum, cc),
        (hi_r, np.maximum, rr + 1),
        (hi_c, np.maximum, cc + 1),
    ):
        op.at(at, kk, v)
    boxes: list[tuple[int, int, int, NDArray[np.int32]]] = []
    for k in np.nonzero(hi_r)[0].tolist():  # each instance in its bounding box with a margin
        r0, r1 = max(lo_r[k] - pad, 0), min(hi_r[k] + pad, h)
        c0, c1 = max(lo_c[k] - pad, 0), min(hi_c[k] + pad, w)
        boxes.append((k, r0, c0, arg[r0 * up : r1 * up, c0 * up : c1 * up]))
        m: NDArray[np.float32] = (labels[r0:r1, c0:c1] == k).astype(np.float32)
        if s.sigma > 0:
            m = cast(NDArray[np.float32], cv2.GaussianBlur(m, (ksize, ksize), s.sigma, borderType=cv2.BORDER_REFLECT))
        v = cast(NDArray[np.float32], cv2.resize(m, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR))  # pixel-centre aligned, edges held
        b, a = best[r0 * up : r1 * up, c0 * up : c1 * up], arg[r0 * up : r1 * up, c0 * up : c1 * up]
        win = v > b
        b[win] = v[win]
        a[win] = k
    pieces = [  # traced in each instance's window (it can't win outside it): much less raster than the whole tile
        (k, shape(g))
        for k, r0, c0, a in boxes
        for g, _ in shapes(a, mask=a == k, connectivity=4, transform=Affine(1 / up, 0, c0, 0, 1 / up, r0))
    ]
    return [(k, p) for k, p in pieces if isinstance(p, Polygon) and p.area >= max(2 / up, s.min_area)]


def polygons(g: BaseGeometry) -> list[Polygon]:
    """The non-empty polygons of a geometry."""
    return [p for p in shapely.get_parts(shapely.get_parts(g)) if isinstance(p, Polygon) and not p.is_empty]


def is_round(g: Polygon, s: Settings) -> bool:
    if g.area < s.min_area:
        return False
    q = shapely.simplify(g, 0.3 * s.up / 4, preserve_topology=False)  # the sub-pixel staircase inflates the perimeter
    circularity = 4 * math.pi * q.area / max(q.length, 1e-9) ** 2
    return circularity >= s.round_circ and g.area / max(min_rect(g).area, 1e-9) <= s.round_rect


def ellipse(g: Polygon, s: Settings) -> Polygon | None:
    """The ellipse with the outline's area and second moments, if it has IoU >= round_fit with it; then the circle of
    its area instead when it is nearly one."""
    pts = np.asarray(g.exterior.coords, np.float64)
    if len(pts) < 6:
        return None
    m = cv2.moments(pts.astype(np.float32))
    if m["m00"] < 1e-9:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    mxx, myy, mxy = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    d = math.hypot((mxx - myy) / 2, mxy)
    if (mxx + myy) / 2 - d <= 0:
        return None
    ea, eb = 2 * math.sqrt((mxx + myy) / 2 + d), 2 * math.sqrt((mxx + myy) / 2 - d)  # a solid ellipse's axis² / 4
    e = ngon(cx, cy, ea, eb, 0.5 * math.atan2(2 * mxy, mxx - myy), s.round_n)
    union = e.union(g).area
    if not (e.is_valid and union > 0 and e.intersection(g).area / union >= s.round_fit):
        return None
    return ngon(cx, cy, math.sqrt(ea * eb), math.sqrt(ea * eb), 0, s.round_n) if eb >= s.round_aspect * ea else e


def ngon(cx: float, cy: float, ea: float, eb: float, angle: float, n: int) -> Polygon:
    """The ellipse with centre (cx, cy), semi-axes ea, eb and `angle` as an n-gon."""
    t = 2 * np.pi * np.arange(n) / n
    u, v = ea * np.cos(t), eb * np.sin(t)
    ca, sa = math.cos(angle), math.sin(angle)
    return Polygon(np.column_stack([cx + u * ca - v * sa, cy + u * sa + v * ca]))


def min_rect(g: Polygon) -> BaseGeometry:
    with np.errstate(divide="ignore", invalid="ignore"):  # GEOS's oriented envelope trips numpy's float flags
        return shapely.minimum_rotated_rectangle(g)


def main_axis(p: Polygon) -> float:
    """The direction of the longer side of the minimum rotated rectangle."""
    e = np.diff(shapely.get_coordinates(min_rect(p))[:3], axis=0)
    i = int(np.argmax(np.hypot(e[:, 0], e[:, 1])))
    return math.atan2(e[i, 1], e[i, 0])


def edge_axis(p: Polygon) -> float | None:
    """The axis of the walls: the length-weighted mean edge direction mod 90°, then that of the edges within 15° of it.
    Where steps or a ragged side make the minimum rotated rectangle square to the tile, this still follows the walls."""
    e = np.diff(np.asarray(p.exterior.coords), axis=0)
    length, a = np.hypot(e[:, 0], e[:, 1]), np.arctan2(e[:, 1], e[:, 0])
    sx, sy = np.sum(length * np.cos(4 * a)), np.sum(length * np.sin(4 * a))
    if length.sum() == 0 or math.hypot(sx, sy) < 1e-9 * length.sum():
        return None
    axis = math.atan2(sy, sx) / 4
    dev = (a - axis + np.pi / 4) % (np.pi / 2) - np.pi / 4
    near = np.abs(dev) <= math.radians(15)
    return axis + float(np.sum(length[near] * dev[near]) / length[near].sum()) if near.any() else axis


def snap(p: Polygon, s: Settings) -> BaseGeometry:
    """The piece squared to the minimum rotated rectangle's axis or to its walls' axis, whichever result is nearer the
    piece; the piece itself when neither snap is taken."""
    if p.area < s.min_area:
        return p
    tried = [t for axis in (main_axis(p), edge_axis(p)) if axis is not None and (t := snap_to(p, axis, s)) is not None]
    if not tried:
        return p
    q = min(tried, key=lambda t: t[1])[0]
    return q.difference(shapely.union_all([Polygon(h) for h in p.interiors])) if p.interiors else q


def snap_to(p: Polygon, axis: float, s: Settings) -> tuple[Polygon, float] | None:
    """The outer ring squared to `axis` and the area of its difference from the piece; None if the snap moves the area
    by > 15 % or the shape by > 30 %."""
    ring = snap_ring(np.asarray(p.exterior.coords)[:-1], axis, s)
    if ring is None:
        return None
    q = Polygon(ring)
    if not q.is_valid:
        parts = polygons(shapely.make_valid(q))
        if not parts:
            return None
        q = Polygon(max(parts, key=lambda g: g.area).exterior)
    q = shapely.simplify(q, 0.05, preserve_topology=False)  # drop exactly collinear points
    x = q.symmetric_difference(p).area
    if q.is_empty or q.area == 0 or abs(q.area - p.area) > 0.15 * p.area or x > 0.3 * p.area:
        return None
    return q, x


def snap_ring(c: Floats, axis: float, s: Settings, jog: float = 1.5) -> Floats | None:
    """An open ring (n, 2) with its near-axis edges made axis-parallel (H, V) and the rest left free (F), the corners
    re-intersected; None if it can't be done."""
    ca, sa = math.cos(axis), math.sin(axis)
    rot = np.array([[ca, sa], [-sa, ca]])  # into the axis' frame
    p = c @ rot.T
    n = len(p)
    if n < 4:
        return None
    d = np.roll(p, -1, 0) - p
    length = np.hypot(d[:, 0], d[:, 1])
    theta = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    kind = np.where((theta < s.snap_deg) | (theta > 180 - s.snap_deg), 0, np.where(abs(theta - 90) < s.snap_deg, 1, 2))
    starts = [i for i in range(n) if kind[i] != kind[i - 1] or kind[i] == 2]
    if not starts:
        return None
    groups: list[list[int]] = []
    for i in (starts[0] + j for j in range(n)):
        i %= n
        if groups and kind[i] == kind[groups[-1][-1]] and kind[i] != 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    lines: list[Line] = []
    for g in groups:
        a, b, wt = p[g], p[[(i + 1) % n for i in g]], length[g] + 1e-9
        mid = np.sum(wt[:, None] * (a + b) / 2, axis=0) / wt.sum()
        lines.append(("H", float(mid[1])) if kind[g[0]] == 0 else ("V", float(mid[0])) if kind[g[0]] == 1 else ("F", a[0], b[-1]))
    origin = [p[g[0]] for g in groups]
    if s.chamfer > 0:
        lines, origin = drop_chamfers(lines, origin, s.chamfer, s.corner, jog)
    if len(lines) < 3:
        return None
    out: list[Floats] = []
    for j, o in enumerate(origin):
        l1, l2 = lines[j - 1], lines[j]
        q = intersect(l1, l2)
        if q is None or math.dist(q, o) > s.max_move:
            q = o.copy()  # keep the point, on the snapped line(s) where it has one
            for line in (l1, l2):
                if line[0] != "F":
                    q[1 if line[0] == "H" else 0] = line[1]
        out.append(q)
    return np.asarray(out) @ rot


def drop_chamfers(lines: list[Line], origin: list[Floats], chamfer: float, corner: float, jog: float) -> tuple[list[Line], list[Floats]]:
    """Drop runs of free edges between an H and a V line that are short (< `chamfer`) or a straight cut of a corner
    whose walls need lengthening by at most `corner` of their length to meet (the corner becomes square), and short runs
    between two parallel lines less than `jog` apart (merged)."""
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
            total = sum(free_length(lines[r]) for r in run)
            a, b = lines[j], lines[k]
            if a[0] == "F" or b[0] == "F":  # never: the run stops at the first line that is not free
                continue
            merged: Wall | None
            if total < chamfer and a[0] == b[0] and abs(a[1] - b[1]) < jog:
                drop = [*run, k]
                merged = ("H", (a[1] + b[1]) / 2) if a[0] == "H" else ("V", (a[1] + b[1]) / 2)
            elif {a[0], b[0]} == {"H", "V"} and (
                total < chamfer
                or (
                    small_corner(a, b, origin[j], origin[run[0]], origin[k], origin[(k + 1) % m], corner)
                    and straight([*(origin[r] for r in run), origin[k]], jog)
                )
            ):
                drop, merged = run, None
            else:
                continue
            if m - len(drop) < 4:
                continue
            if merged is not None:
                lines[j] = merged
            keep = [t for t in range(m) if t not in drop]
            lines, origin = [lines[t] for t in keep], [origin[t] for t in keep]
            changed = True
            break
    return lines, origin


def free_length(line: Line) -> float:
    return math.dist(line[1], line[2]) if line[0] == "F" else 0.0


def small_corner(a: Line, b: Line, a0: Floats, a1: Floats, b0: Floats, b1: Floats, corner: float) -> bool:
    """Whether the corner of the H / V lines `a` (from a0 to a1) and `b` (from b0 to b1) lengthens each of them by at
    most `corner` of its length, beyond the run of free edges from a1 to b0 that cuts it."""
    q = intersect(a, b)
    return q is not None and math.dist(q, a1) <= corner * math.dist(a1, a0) and math.dist(q, b0) <= corner * math.dist(b1, b0)


def straight(points: list[Floats], jog: float) -> bool:
    """Whether the run through `points` stays within max(`jog`, 15 % of its chord) of its chord: a cut corner, not a
    step or a wing (which squaring the corner would erase)."""
    (x0, y0), (x1, y1) = (float(v) for v in points[0]), (float(v) for v in points[-1])
    chord = math.hypot(x1 - x0, y1 - y0)
    tol = max(jog, 0.15 * chord)
    return chord > 0 and all(
        abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / chord <= tol for x, y in (map(float, q) for q in points[1:-1])
    )


def intersect(l1: Line, l2: Line) -> Floats | None:
    """Where two lines cross, None if they are within 20° of parallel."""

    def point_direction(line: Line) -> tuple[Floats, Floats]:
        if line[0] == "H":
            return np.array([0.0, line[1]]), np.array([1.0, 0.0])
        if line[0] == "V":
            return np.array([line[1], 0.0]), np.array([0.0, 1.0])
        return line[1], line[2] - line[1]

    (p1, d1), (p2, d2) = point_direction(l1), point_direction(l2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    n1, n2 = math.hypot(float(d1[0]), float(d1[1])), math.hypot(float(d2[0]), float(d2[1]))
    if n1 == 0 or n2 == 0 or abs(den) / (n1 * n2) < math.sin(math.radians(20)):
        return None
    return p1 + ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den * d1


def pixel_outlines(labels: Labels, simplify_px: float = 1.0) -> list[Outline]:
    """Instance ids (H, W) -> their pixel-edge outlines, each piece simplified by `simplify_px` (Douglas-Peucker) where
    that keeps it valid."""
    found: dict[int, list[Polygon]] = {}
    for g, k in shapes(labels.astype(np.int32), mask=labels > 0, connectivity=4):
        p = shape(g)
        if not isinstance(p, Polygon):  # never: rasterio traces polygons
            continue
        q = shapely.simplify(p, simplify_px, preserve_topology=False) if simplify_px > 0 else p
        # simplifying without topology can split a piece in two or empty it: keep the traced piece then
        found.setdefault(int(k), []).append(q if q.geom_type == "Polygon" and q.is_valid and q.area > 0 else p)
    return [(k, MultiPolygon(ps)) for k, ps in sorted(found.items())]
