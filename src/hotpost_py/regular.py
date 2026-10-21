"""Python mirror of rust/src/regular.rs: regular outlines for a label map: sub-pixel walls, simplified, edges snapped square to each
building's axis; round huts stay round.

1. Each instance's indicator is blurred (`sigma`), upsampled `up` times and the argmax against a 0.5 background taken. Its outlines are an
   exact sub-pixel coverage: touching neighbours share their wall vertices. Pieces under `min_area` are dropped.
2. Round instances (circularity >= `round_circ` and area / minimum rotated rectangle <= `round_rect`) become a `round_n`-gon of the
   ellipse with their second moments when it has IoU >= `round_fit` with the outline, the circle of its area when its minor / major
   axis is >= `round_aspect`; else they are squared like the rest.
3. The rest: the coverage simplification of polygons.py at `tolerance`, then every edge within `snap_deg` of the polygon's main axis or
   its perpendicular is made exactly parallel to it, runs of diagonal edges at a corner are dropped when shorter than `chamfer` px or when
   the walls they cut need lengthening by at most `corner` of their length to meet (and are a straight cut), and corners are re-intersected.
   A snap that moves a corner more than `max_move` px, changes the area by > 15 % or the shape by > 30 % is not taken. The main axis is
   tried twice, from the minimum rotated rectangle and from the walls' directions; the snap nearer the polygon wins.
4. Overlaps are removed, round huts first, then larger first.

Lengths are px of a 512-px tile and scaled to the label map's grid. Coordinates are pixels, x right, y down. Steps 1-3 up to the
snapping are the Rust's arithmetic in the same order (the sub-pixel cover and the simplified walls are identical); the boolean ops
(union, difference, xor, make_valid) are GEOS here and i_overlay in Rust, so the outlines agree to float precision, not bit for bit.
"""

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from hotpost_py import geo
from hotpost_py.polygons import Poly, keep_components, per_component, simplify_coverage, trace

REFERENCE_GRID = 512.0


@dataclass(frozen=True)
class Settings:
    sigma: float = 1.0
    up: int = 4
    tolerance: float = 6.0
    snap_deg: float = 25.0
    chamfer: float = 6.0
    corner: float = 0.35  # a diagonal corner is squared when the walls it cuts are lengthened by at most this share of their length
    max_move: float = 3.0
    round_circ: float = 0.85
    round_rect: float = 0.84
    round_fit: float = 0.9
    round_aspect: float = 0.8  # a round hut whose ellipse's minor / major axis is at least this becomes a circle
    round_n: int = 16
    min_area: float = 4.0  # px²: smaller pieces are dropped

    def scaled(self, grid: int) -> "Settings":
        f = grid / REFERENCE_GRID
        return replace(self, sigma=self.sigma * f, tolerance=self.tolerance * f, chamfer=self.chamfer * f, max_move=self.max_move * f, min_area=self.min_area * f * f)


def outlines(labels: np.ndarray, h: int, w: int, settings: Settings) -> list[tuple[int, MultiPolygon]]:
    """Instance id -> its regular outline in pixel coordinates, ids of instances that vanish left out. `labels` is [h, w], 0 = background."""
    s = settings.scaled(h)
    up = max(s.up, 1)
    n = max(int(labels.max(initial=0)), 0)
    if n == 0:
        return []
    # 1. the sub-pixel cover, its 4-connected pieces, the ones big enough
    hu, wu = h * up, w * up
    arg = cover(labels, h, w, n, s)
    t = trace(arg)
    ncomp = len(t.comp_label)
    count = np.bincount(t.comp.ravel(), minlength=ncomp).tolist()
    sub = float(up * up)
    min_px = max(2.0 / up, s.min_area)
    kept = [c > 0 and count[c] / sub >= min_px for c in range(ncomp)]
    polys = per_component(t)
    pieces: list[list[int]] = [[] for _ in range(n + 1)]
    for c in range(1, ncomp):
        if kept[c] and polys[c] and len(polys[c][0]) >= 4:
            pieces[t.comp_label[c]].append(c)

    def area(k: int) -> int:
        return sum(count[c] for c in pieces[k])

    ids = sorted((k for k in range(1, n + 1) if pieces[k]), key=lambda k: (-area(k), k))

    # 2. round huts
    scale = 1.0 / up
    round_ = [False] * (n + 1)
    huts: list[tuple[int, MultiPolygon]] = []
    for k in ids:
        if len(pieces[k]) == 1:
            g = to_polygon(polys[pieces[k][0]], scale)
            if is_round(g, s) and (e := ellipse(g, s)) is not None:
                round_[k] = True
                huts.append((k, MultiPolygon([e])))
    # 3. the rest: one coverage, simplified, then each piece squared
    #    (the trace of the cover with the other pieces blanked, taken from `t` instead of traced again)
    comp_label = np.asarray(t.comp_label, np.int32)
    rest = np.asarray(kept) & ~np.asarray(round_)[comp_label]
    assert t.comp.shape == (hu, wu)
    simple = simplify_coverage(keep_components(t, rest), s.tolerance * up)
    squared = [(k, union_all([snap(to_polygon(p, scale), s) for p in ps])) for k, ps in simple]
    squared.sort(key=lambda kg: (-geo.unsigned_area(kg[1]), kg[0]))
    # 4. no overlaps
    order = huts + squared
    resolved = resolve([g for _, g in order], s.min_area)
    return [(k, g) for (k, _), g in zip(order, resolved) if g is not None]


def cover(labels: np.ndarray, h: int, w: int, n: int, s: Settings) -> np.ndarray:
    """The argmax of the blurred, upsampled indicators against a 0.5 background, [h * up, w * up]: an exact sub-pixel coverage."""
    up = max(s.up, 1)
    best = np.full((h * up, w * up), 0.5, np.float32)
    arg = np.zeros((h * up, w * up), np.int32)
    # bounding boxes (r0, r1, c0, c1), exclusive ends
    rr, cc = np.nonzero(labels > 0)
    kk = labels[rr, cc]
    r0, c0 = np.full(n + 1, h), np.full(n + 1, w)
    r1, c1 = np.zeros(n + 1, np.intp), np.zeros(n + 1, np.intp)
    np.minimum.at(r0, kk, rr)
    np.maximum.at(r1, kk, rr + 1)
    np.minimum.at(c0, kk, cc)
    np.maximum.at(c1, kk, cc + 1)
    pad = math.ceil(3.0 * s.sigma) + 2
    kernel = gaussian_kernel(s.sigma)
    for k in range(1, n + 1):
        if r1[k] == 0:
            continue
        a0, a1, b0, b1 = max(r0[k] - pad, 0), min(r1[k] + pad, h), max(c0[k] - pad, 0), min(c1[k] + pad, w)
        m = (labels[a0:a1, b0:b1] == k).astype(np.float32)
        soft = blur(m, kernel) if len(kernel) > 1 else m
        v = upsample(soft, up)
        b = best[a0 * up : a1 * up, b0 * up : b1 * up]
        a = arg[a0 * up : a1 * up, b0 * up : b1 * up]
        win = v > b
        b[win] = v[win]
        a[win] = k
    return arg


def gaussian_kernel(sigma: float) -> np.ndarray:
    """scipy.ndimage.gaussian_filter's kernel: radius int(4 sigma + 0.5)"""
    if sigma <= 0:
        return np.ones(1)
    r = int(4.0 * sigma + 0.5)
    k = np.array([math.exp(-0.5 * (x / sigma) ** 2) for x in range(-r, r + 1)])
    total = 0.0
    for v in k:
        total += v
    return k / total


def reflect(i: np.ndarray, n: int) -> np.ndarray:
    """scipy's mode "reflect" (d c b a | a b c d | d c b a)"""
    m = np.mod(i, 2 * n)
    return np.where(m >= n, 2 * n - 1 - m, m)


def blur(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """separable blur, rows then columns, as scipy.ndimage.gaussian_filter; f64 sums in the kernel's order, rounded to f32"""
    h, w = m.shape
    r = len(k) // 2
    m64 = m.astype(np.float64)
    a = np.zeros((h, w))
    for j, kj in enumerate(k):
        a = a + kj * m64[reflect(np.arange(h) + j - r, h), :]
    a = a.astype(np.float32).astype(np.float64)
    b = np.zeros((h, w))
    for j, kj in enumerate(k):
        b = b + kj * a[:, reflect(np.arange(w) + j - r, w)]
    return b.astype(np.float32)


def upsample(m: np.ndarray, up: int) -> np.ndarray:
    """pixel-centre aligned bilinear upsampling by `up`, edges held (scipy map_coordinates order 1, mode "nearest"), in f32"""
    h, w = m.shape

    def taps(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = (np.arange(n * up) + 0.5) / up - 0.5
        f = np.floor(c)
        return np.clip(f, 0, n - 1).astype(np.intp), np.clip(f + 1, 0, n - 1).astype(np.intp), (c - f).astype(np.float32)

    (x0, x1, fx), (y0, y1, fy) = taps(w), taps(h)
    rows = m[:, x0] * (np.float32(1) - fx) + m[:, x1] * fx
    return rows[y0] * (np.float32(1) - fy)[:, None] + rows[y1] * fy[:, None]


def to_polygon(p: Poly, scale: float) -> Polygon:
    return Polygon([(x * scale, y * scale) for x, y in p[0]], [[(x * scale, y * scale) for x, y in r] for r in p[1:]])


def make_valid(g) -> MultiPolygon:
    """the geometry with its self-intersections resolved (even-odd), as shapely.make_valid does for a bowtie"""
    if g.is_empty:
        return geo.multi(g)
    return geo.union(g, geo.EMPTY)


def union_all(parts: list) -> MultiPolygon:
    if not parts:
        return geo.EMPTY
    if len(parts) == 1:
        return parts[0]
    g = parts[0]
    for p in parts[1:]:
        g = geo.union(g, p)
    return g


def resolve(geoms: list, min_area: float) -> list:
    """Each geometry minus the ones placed before it, as its polygon parts >= min_area (None when nothing is left)."""
    placed: list = []
    out: list = []
    for g in geoms:
        g = make_valid(g)
        bb = geo.bounding_rect(g)
        if bb is not None:
            for p, pb in placed:
                if geo.rects_intersect(bb, pb) and geo.intersects(g, p):
                    g = geo.difference(g, p)
        parts = [p for p in g.geoms if geo.polygon_area(p) >= min_area]
        if not parts:
            out.append(None)
            continue
        g = MultiPolygon(parts)
        placed.append((g, geo.bounding_rect(g)))
        out.append(g)
    return out


def ring_length(r) -> float:
    c = np.asarray(r, np.float64)
    seg = np.hypot(c[1:, 0] - c[:-1, 0], c[1:, 1] - c[:-1, 1])
    return float(np.cumsum(seg)[-1]) if len(seg) else 0.0


def perimeter(p: Polygon) -> float:
    total = ring_length(p.exterior.coords)
    for h in p.interiors:
        total += ring_length(h.coords)
    return total


def is_round(g: Polygon, s: Settings) -> bool:
    a = geo.polygon_area(g)
    if a < s.min_area:
        return False
    q = geo.simplify(g, 0.3 * s.up / 4.0)  # the 1/up px staircase of the cover outline inflates the perimeter
    circularity = 4.0 * math.pi * geo.polygon_area(q) / max(perimeter(q), 1e-9) ** 2
    r = geo.minimum_rotated_rect(g)
    rect = geo.polygon_area(Polygon(r)) if r is not None else 0.0
    return circularity >= s.round_circ and a / max(rect, 1e-9) <= s.round_rect


def ellipse(g: Polygon, s: Settings) -> Polygon | None:
    """The ellipse with the outline's area moments, as a round_n-gon, if it fits the outline (IoU >= round_fit); then the circle of its
    area instead when it is nearly one (minor / major axis >= round_aspect)."""
    m = moments(list(g.exterior.coords))
    if m is None:
        return None
    e = ngon(*m, s.round_n)
    union = geo.unsigned_area(geo.union(e, g))
    if not (geo.is_valid(e) and union > 0 and geo.unsigned_area(geo.intersection(e, g)) / union >= s.round_fit):
        return None
    cx, cy, ea, eb, _ = m
    return ngon(cx, cy, math.sqrt(ea * eb), math.sqrt(ea * eb), 0.0, s.round_n) if eb >= s.round_aspect * ea else e


def moments(r: list) -> tuple[float, float, float, float, float] | None:
    """The ellipse whose area and second moments are those of the ring's region (a disc's own): its centre, semi-axes and angle."""
    if len(r) < 6:
        return None
    a = cx = cy = sxx = syy = sxy = 0.0
    for (x0, y0), (x1, y1) in zip(r, r[1:]):
        cr = x0 * y1 - x1 * y0
        a += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
        sxx += (x0 * x0 + x0 * x1 + x1 * x1) * cr
        syy += (y0 * y0 + y0 * y1 + y1 * y1) * cr
        sxy += (x0 * y1 + 2.0 * x0 * y0 + 2.0 * x1 * y1 + x1 * y0) * cr
    a /= 2.0
    if abs(a) < 1e-9:
        return None
    cx, cy = cx / (6.0 * a), cy / (6.0 * a)
    mxx = sxx / (12.0 * a) - cx * cx
    myy = syy / (12.0 * a) - cy * cy
    mxy = sxy / (24.0 * a) - cx * cy
    mean = (mxx + myy) / 2.0
    d = math.sqrt(((mxx - myy) / 2.0) ** 2 + mxy * mxy)
    l1, l2 = mean + d, mean - d
    if l2 <= 0:
        return None
    # a solid ellipse's variance along a semi-axis is axis² / 4
    return cx, cy, 2.0 * math.sqrt(l1), 2.0 * math.sqrt(l2), 0.5 * math.atan2(2.0 * mxy, mxx - myy)


def ngon(cx: float, cy: float, ea: float, eb: float, th: float, n: int) -> Polygon:
    """The ellipse with centre (cx, cy), semi-axes ea, eb and angle th as an n-gon."""
    st, ct = geo.sincos(th)
    pts = []
    for i in range(n):
        t = 2.0 * math.pi * i / n
        sin_t, cos_t = geo.sincos(t)
        u, v = ea * cos_t, eb * sin_t
        pts.append((cx + u * ct - v * st, cy + u * st + v * ct))
    return Polygon(pts + pts[:1])


def main_axis(p: Polygon) -> float | None:
    c = geo.minimum_rotated_rect(p)
    if c is None or len(c) < 3:
        return None
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    e = e1 if geo.hypot(*e1) >= geo.hypot(*e2) else e2
    return math.atan2(e[1], e[0])


def edge_axis(p: Polygon) -> float | None:
    """The axis of the walls: the length-weighted mean edge direction mod 90°, then that of the edges within 15° of it (so diagonal edges don't
    pull it). Where steps or a ragged side make the minimum rotated rectangle square to the tile, this still follows the walls."""
    c = list(p.exterior.coords)
    edges = []
    for (x0, y0), (x1, y1) in itertools.pairwise(c):
        dx, dy = x1 - x0, y1 - y0
        length = geo.hypot(dx, dy)
        if length > 0:
            edges.append((math.atan2(dy, dx), length))
    sx = sy = sw = 0.0
    for a, length in edges:
        sx += length * math.cos(4.0 * a)
        sy += length * math.sin(4.0 * a)
        sw += length
    if sw == 0 or geo.hypot(sx, sy) < 1e-9 * sw:
        return None
    axis = math.atan2(sy, sx) / 4.0
    nd = nw = 0.0
    for a, length in edges:
        d = (a - axis + math.pi / 4) % (math.pi / 2) - math.pi / 4  # the edge's deviation from the axis, mod 90°
        if abs(d) <= math.radians(15.0):
            nd += length * d
            nw += length
    return axis + nd / nw if nw > 0 else axis


def snap(p: Polygon, s: Settings) -> MultiPolygon:
    """The piece squared to the minimum rotated rectangle's axis or to its walls' axis (`edge_axis`), whichever outline is nearer the piece's own."""
    keep = MultiPolygon([p])
    pa = geo.polygon_area(p)
    if pa < s.min_area:
        return keep
    best = None
    for axis in (main_axis(p), edge_axis(p)):
        if axis is None:
            continue
        r = snap_to(p, pa, axis, s)
        if r is not None and (best is None or r[1] < best[1]):
            best = r
    if best is None:
        return keep
    qm = best[0]
    if not p.interiors:
        return qm
    holes = MultiPolygon([Polygon(h) for h in p.interiors])
    return geo.difference(qm, holes)


def snap_to(p: Polygon, pa: float, axis: float, s: Settings) -> tuple[MultiPolygon, float] | None:
    """The piece's outer ring squared to `axis` and the area of its difference from the piece; None if the snap is not taken."""
    ring = snap_ring(list(p.exterior.coords)[:-1], axis, s, 1.5)
    if ring is None:
        return None
    q = Polygon(ring + ring[:1])
    if not geo.is_valid(q):
        parts = list(make_valid(q).geoms)
        if not parts:
            return None
        q = Polygon(max(parts, key=geo.polygon_area).exterior)
    q = geo.simplify(q, 0.05)  # drop exactly collinear points
    qa = geo.polygon_area(q)
    qm = MultiPolygon([q])
    x = geo.unsigned_area(geo.xor(qm, MultiPolygon([p])))
    if qa == 0 or abs(qa - pa) > 0.15 * pa or x > 0.3 * pa:
        return None
    return qm, x


# a line of the snapped ring: ("H", y), ("V", x) or ("F", a, b) (free, through a and b)


def snap_ring(c: list, axis: float, s: Settings, jog: float) -> list | None:
    """An open ring [(x, y)] with its near-axis edges made axis-parallel (H, V), the rest left free (F); None if it can't be done."""
    sa, ca = geo.sincos(-axis)
    p = [(ca * x - sa * y, sa * x + ca * y) for x, y in c]
    n = len(p)
    if n < 4:
        return None
    length = [0.0] * n
    kind = [0] * n  # 0 H, 1 V, 2 free
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length[i] = geo.hypot(dx, dy)
        theta = (math.atan2(dy, dx) * (180.0 / math.pi)) % 180.0  # Rust's to_degrees().rem_euclid(180.0)
        kind[i] = 0 if theta < s.snap_deg or theta > 180.0 - s.snap_deg else 1 if abs(theta - 90.0) < s.snap_deg else 2
    starts = [i for i in range(n) if kind[i] != kind[i - 1] or kind[i] == 2]
    if not starts:
        return None
    first = starts[0]
    groups: list[list[int]] = []
    cur = [first]
    for j in range(1, n):
        i = (first + j) % n
        if kind[i] == kind[cur[-1]] and kind[i] != 2:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    lines = []
    for g in groups:
        wsum = 0.0
        for i in g:
            wsum += length[i] + 1e-9

        def mean(ax: int) -> float:
            acc = 0.0
            for i in g:
                acc += (length[i] + 1e-9) * (p[i][ax] + p[(i + 1) % n][ax]) / 2.0
            return acc / wsum

        lines.append(("H", mean(1)) if kind[g[0]] == 0 else ("V", mean(0)) if kind[g[0]] == 1 else ("F", p[g[0]], p[(g[-1] + 1) % n]))
    origin = [p[g[0]] for g in groups]
    if s.chamfer > 0:
        lines, origin = drop_chamfers(lines, origin, s.chamfer, s.corner, jog)
    m = len(lines)
    if m < 3:
        return None
    out = []
    for j in range(m):
        l1, l2 = lines[j - 1], lines[j]
        o = origin[j]
        q = intersect(l1, l2)
        if q is None or geo.hypot(q[0] - o[0], q[1] - o[1]) > s.max_move:
            q = list(o)  # keep the point, on the snapped line(s) where it has one
            for line in (l1, l2):
                if line[0] == "H":
                    q[1] = line[1]
                elif line[0] == "V":
                    q[0] = line[1]
        out.append(q)
    return [(v[0] * ca + v[1] * sa, -v[0] * sa + v[1] * ca) for v in out]


def drop_chamfers(lines: list, origin: list, chamfer: float, corner: float, jog: float) -> tuple[list, list]:
    """Drop runs of free edges between an H and a V line that are short (< `chamfer`) or are a straight cut of a corner whose walls they shorten
    by at most `corner` of their length (the corner becomes square), and short runs between two parallel lines less than `jog` apart (merged)."""

    def free_length(line) -> float:
        return geo.hypot(line[2][0] - line[1][0], line[2][1] - line[1][1]) if line[0] == "F" else 0.0

    changed = True
    while changed and len(lines) > 4:
        changed = False
        m = len(lines)
        for j in range(m):
            if lines[j][0] == "F" or lines[(j + 1) % m][0] != "F":
                continue
            run, k = [], (j + 1) % m
            while lines[k][0] == "F" and len(run) < m:
                run.append(k)
                k = (k + 1) % m
            if k == j and len(run) >= m - 1:
                break
            total = 0.0
            for r in run:
                total += free_length(lines[r])
            a, b = lines[j], lines[k]
            if total < chamfer and a[0] == b[0] and a[0] in "HV" and abs(a[1] - b[1]) < jog:
                drop, replace_ = run + [k], (a[0], (a[1] + b[1]) / 2.0)
            elif {a[0], b[0]} == {"H", "V"} and (
                total < chamfer
                or small_corner(a, b, origin[j], origin[run[0]], origin[k], origin[(k + 1) % m], corner)
                and straight([origin[r] for r in run] + [origin[k]], jog)
            ):
                drop, replace_ = run, None
            else:
                continue
            if m - len(drop) < 4:
                continue
            if replace_ is not None:
                lines[j] = replace_
            keep = [t for t in range(m) if t not in drop]
            lines, origin = [lines[t] for t in keep], [origin[t] for t in keep]
            changed = True
            break
    return lines, origin


def small_corner(a, b, a0, a1, b0, b1, corner: float) -> bool:
    """Whether the corner of the H / V lines `a` (from a0 to a1) and `b` (from b0 to b1) lengthens each of them by at most `corner` of its
    length, beyond the run of free edges from a1 to b0 that cuts it."""
    q = intersect(a, b)
    if q is None:
        return False
    return geo.hypot(q[0] - a1[0], q[1] - a1[1]) <= corner * geo.hypot(a1[0] - a0[0], a1[1] - a0[1]) and geo.hypot(
        q[0] - b0[0], q[1] - b0[1]
    ) <= corner * geo.hypot(b1[0] - b0[0], b1[1] - b0[1])


def straight(points: list, jog: float) -> bool:
    """Whether the run through `points` stays within max(`jog`, 15 % of its chord) of the chord from its first to its last point: a cut corner,
    not a step or a wing (which squaring the corner would erase)."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    chord = geo.hypot(x1 - x0, y1 - y0)
    if chord == 0:
        return False
    tol = max(jog, 0.15 * chord)
    return all(abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) / chord <= tol for x, y in points[1:-1])


def intersect(l1, l2) -> tuple[float, float] | None:
    def pd(line):
        if line[0] == "H":
            return (0.0, line[1]), (1.0, 0.0)
        if line[0] == "V":
            return (line[1], 0.0), (0.0, 1.0)
        a, b = line[1], line[2]
        return a, (b[0] - a[0], b[1] - a[1])

    (p1, d1), (p2, d2) = pd(l1), pd(l2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    n1, n2 = geo.hypot(*d1), geo.hypot(*d2)
    if n1 == 0 or n2 == 0 or abs(den) / (n1 * n2) < math.sin(math.radians(20.0)):
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])
