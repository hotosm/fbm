"""Python mirror of rust/src/polygons.rs: label map -> polygons in pixel coordinates (x right, y down, pixel (r, c) covers [c, c+1] x [r, r+1]).

`trace` + `per_component` / `polygons`: what rasterio.features.shapes(labels, mask=labels > 0) gives (GDAL polygonize, 4-connected):
one polygon per 4-connected component of equal ids, pixel-edge vertices (corners only), holes included. Where a component touches itself
diagonally the ring takes the outer turn, so it becomes an exterior plus a hole touching it at that point.
`simplify_coverage`: shared-edge aware Visvalingam-Whyatt on that coverage, each wall simplified once and used by both sides.

Same functions, same steps and the same integer results as the Rust. Only `components4` and the edge following of `trace` are numpy
(and OpenCV) instead of a per-pixel loop; they give the same components, numbered the same, and the same rings in the same order.
A ring is a list of (x, y), closed; a polygon (Poly) is [exterior, hole, ...].
"""

import heapq
from array import array
from dataclasses import dataclass

import cv2
import numpy as np

Ring = list  # [(x, y), ...], closed: first == last
Poly = list  # [exterior, hole, ...]

# directions E, S, W, N (y down); a right turn is +1
DX = (1, 0, -1, 0)
DY = (0, 1, 0, -1)
SIDE = ((0, 0), (0, -1), (-1, -1), (-1, 0))  # (dy, dx) of the pixel whose side is the edge leaving a vertex in direction d (on its right)


@dataclass
class TRing:
    comp: int
    verts: list  # unit steps (x, y), open (the start is not repeated)
    outer: bool


@dataclass
class Traced:
    w: int
    h: int
    comp: np.ndarray  # [h, w] 4-connected component per pixel, 0 = background
    comp_label: list  # component -> label id (index 0 unused)
    rings: list  # all rings (TRing), unit-step vertices


def components4(labels: np.ndarray) -> tuple[np.ndarray, list]:
    """The 4-connected components of equal ids > 0, numbered 1.. in the raster order of their first pixel (as the Rust flood fill)."""
    h, w = labels.shape
    comp = np.zeros((h, w), np.int32)
    rr, cc = np.nonzero(labels > 0)
    if not len(rr):
        return comp, [0]
    kk = labels[rr, cc]
    n = int(kk.max())
    r0, c0, r1, c1 = np.full(n + 1, h), np.full(n + 1, w), np.zeros(n + 1, np.intp), np.zeros(n + 1, np.intp)
    np.minimum.at(r0, kk, rr)
    np.minimum.at(c0, kk, cc)
    np.maximum.at(r1, kk, rr + 1)
    np.maximum.at(c1, kk, cc + 1)
    pieces, found = {}, []  # id -> its pieces in its bounding box; (first pixel, id, piece)
    for k in np.nonzero(r1)[0].tolist():
        crop = (labels[r0[k] : r1[k], c0[k] : c1[k]] == k).astype(np.uint8)
        m, lab, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=4, ltype=cv2.CV_32S)
        pieces[k] = lab
        for j in range(1, m):
            top = int(stats[j, cv2.CC_STAT_TOP])
            found.append(((r0[k] + top) * w + c0[k] + int(np.argmax(lab[top] == j)), k, j))
    found.sort()
    lut = {k: np.zeros(int(lab.max()) + 1, np.int32) for k, lab in pieces.items()}
    for number, (_, k, j) in enumerate(found, 1):
        lut[k][j] = number
    for k, lab in pieces.items():
        box = comp[r0[k] : r1[k], c0[k] : c1[k]]
        inside = lab > 0
        box[inside] = lut[k][lab[inside]]
    return comp, [0] + [k for _, k, _ in found]


def trace(labels: np.ndarray) -> Traced:
    labels = np.asarray(labels, np.int32)
    h, w = labels.shape
    comp, comp_label = components4(labels)
    padded = np.zeros((h + 2, w + 2), np.int32)  # pixel (y, x) is padded[y + 1, x + 1]
    padded[1:-1, 1:-1] = comp
    # the edges: the one leaving vertex (x, y) in direction d exists for component c when its pixel (SIDE) is c and the pixel across
    # (left of it) is not. Per direction, the pixels with an edge, the pixel across, and where the edge starts (vertex - pixel)
    across = {0: padded[:-2, 1:-1], 1: padded[1:-1, 2:], 2: padded[2:, 1:-1], 3: padded[1:-1, :-2]}
    start = {0: (0, 0), 1: (0, 1), 2: (1, 1), 3: (1, 0)}  # (dy, dx)
    ds, ys, xs = [], [], []
    for d in range(4):  # in (d, y, x) order: the E edges first, in raster order, as the Rust scan meets them
        py, px = np.nonzero((comp != 0) & (comp != across[d]))
        ds.append(np.full(len(py), d))
        ys.append(py + start[d][0])
        xs.append(px + start[d][1])
    d, y, x = np.concatenate(ds), np.concatenate(ys), np.concatenate(xs)
    c = padded[y + np.take([s[0] for s in SIDE], d) + 1, x + np.take([s[1] for s in SIDE], d) + 1]

    def is_edge(vx: np.ndarray, vy: np.ndarray, t: np.ndarray, c: np.ndarray) -> np.ndarray:
        sy, sx = vy + np.take([s[0] for s in SIDE], t), vx + np.take([s[1] for s in SIDE], t)
        return (padded[sy + 1, sx + 1] == c) & (padded[sy - np.take(DX, t) + 1, sx + np.take(DY, t) + 1] != c)

    # each edge's successor: at its end, the first of a left turn, straight on, a right turn that is an edge of the same component
    ex, ey = x + np.take(DX, d), y + np.take(DY, d)
    nd = np.full(len(d), -1)
    for turn in (3, 0, 1):
        t = (d + turn) % 4
        ok = (nd < 0) & is_edge(ex, ey, t, c)
        nd[ok] = t[ok]
    assert (nd >= 0).all(), "broken ring"
    key = (d * (h + 1) + y) * (w + 1) + x
    nxt = np.searchsorted(key, (nd * (h + 1) + ey) * (w + 1) + ex).tolist()
    xs, ys, cs = x.tolist(), y.tolist(), c.tolist()
    used = bytearray(len(xs))
    rings = []
    for s in range(int(np.count_nonzero(d == 0))):  # a ring starts at the first unused E edge in raster order
        if used[s]:
            continue
        verts, e = [], s
        while True:
            used[e] = 1
            verts.append((xs[e], ys[e]))
            e = nxt[e]
            if e == s:
                break
        v = np.asarray(verts, np.int64)
        vn = np.roll(v, -1, 0)
        area2 = int(np.sum(v[:, 0] * vn[:, 1] - vn[:, 0] * v[:, 1]))
        rings.append(TRing(cs[s], verts, area2 > 0))
    return Traced(w, h, comp, comp_label, rings)


def keep_components(t: Traced, keep: np.ndarray) -> Traced:
    """`t` with only the components `keep[c]`, renumbered in order: what `trace` gives for the labels with the others blanked. Removing
    whole components neither joins nor splits the rest, and an edge of c only asks whether the pixel across is c, so the remaining rings
    and their scan order are unchanged."""
    keep = np.asarray(keep, bool).copy()
    keep[0] = False
    number = np.zeros(len(t.comp_label), np.int32)
    number[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    comp_label = [0] + [k for k, kc in zip(t.comp_label, keep.tolist()) if kc]
    nums = number.tolist()
    rings = [TRing(nums[r.comp], r.verts, r.outer) for r in t.rings if keep[r.comp]]
    return Traced(t.w, t.h, number[t.comp], comp_label, rings)


def corners(v: list) -> list:
    n = len(v)
    out = []
    for i in range(n):
        a, b, c = v[i - 1], v[i], v[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) != 0:
            out.append(b)
    return out


def close(v) -> Ring:
    r = [(float(x), float(y)) for x, y in v]
    if r:
        r.append(r[0])
    return r


def polygons(t: Traced) -> list[tuple[int, list[Poly]]]:
    """label id -> its polygons (exterior + holes, corner vertices only), ids ascending"""
    by_label: dict[int, list[Poly]] = {}
    for c, p in enumerate(per_component(t)):
        if c > 0 and p and len(p[0]) >= 4:
            by_label.setdefault(t.comp_label[c], []).append(p)
    return sorted(by_label.items())


def per_component(t: Traced) -> list[Poly]:
    """component -> its polygon (exterior, then holes; corner vertices only), index 0 unused"""
    ncomp = len(t.comp_label)
    per_comp: list[Poly] = [[] for _ in range(ncomp)]
    holes: list[list[Ring]] = [[] for _ in range(ncomp)]
    for r in t.rings:
        ring = close(corners(r.verts))
        if r.outer:
            per_comp[r.comp].insert(0, ring)
        else:
            holes[r.comp].append(ring)
    for c, hs in enumerate(holes):
        per_comp[c].extend(hs)
    return per_comp


def gather(t: Traced, per_comp: list[Poly], holes: list[list[Ring]]) -> list[tuple[int, list[Poly]]]:
    by_label: dict[int, list[Poly]] = {}
    for c, hs in enumerate(holes):
        per_comp[c].extend(hs)
    for c, p in enumerate(per_comp):
        if c > 0 and p and len(p[0]) >= 4:
            by_label.setdefault(t.comp_label[c], []).append(p)
    return sorted(by_label.items())


class Grid:
    """Alive vertex counts on the (w+1) x (h+1) vertex grid, for the topology guard."""

    def __init__(self, vw: int, vh: int):
        self.vw, self.vh = vw, vh
        self.cnt = array("H", bytes(2 * vw * vh))


def vw(pts: list, area_tol: float, min_keep: int, grid: Grid) -> list:
    """Visvalingam-Whyatt on a chain with fixed ends: drop the vertex of the smallest triangle while it is < area_tol, keeping at least
    `min_keep` vertices. Topology guard (as GEOS/JTS TPVW): a vertex is not dropped when any live vertex of any wall lies in (or on) the
    triangle it would cut off, so walls never cross."""
    n = len(pts)
    if n <= 2:
        return list(pts)
    if area_tol > 0:  # a shortcut, same result: the collinear vertices go first (area 0, by index) and can't be blocked
        pts = drop_collinear(pts, min_keep, grid)
        if len(pts) <= min_keep:
            return pts
        n = len(pts)
    prev = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    alive = [True] * n

    def tri(a: int, b: int, c: int) -> float:
        p, q, r = pts[a], pts[b], pts[c]
        return abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) / 2.0

    area = [0.0] * n
    heap = []  # (area, index): the smallest area first, then the smallest index, as the Rust BinaryHeap
    for i in range(1, n - 1):
        area[i] = tri(i - 1, i, i + 1)
        heap.append((area[i], i))
    heapq.heapify(heap)
    left = n
    cnt, gw, gh = grid.cnt, grid.vw, grid.vh
    while heap:
        ar, i = heapq.heappop(heap)
        if not alive[i] or ar != area[i]:
            continue
        if ar >= area_tol or left <= min_keep:
            break
        p, q = prev[i], nxt[i]
        a, b, c = pts[p], pts[i], pts[q]
        x0, x1 = max(min(a[0], b[0], c[0]), 0), min(max(a[0], b[0], c[0]), gw - 1)
        y0, y1 = max(min(a[1], b[1], c[1]), 0), min(max(a[1], b[1], c[1]), gh - 1)
        blocked = False
        for y in range(y0, y1 + 1):
            row = y * gw
            for x in range(x0, x1 + 1):
                if cnt[row + x] == 0:
                    continue
                z = (x, y)
                if z == a or z == b or z == c:
                    continue
                d1 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
                d2 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0])
                d3 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0])
                if not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0)):
                    blocked = True
                    break
            if blocked:
                break
        if blocked:
            continue
        alive[i] = False
        cnt[b[1] * gw + b[0]] -= 1
        left -= 1
        nxt[p] = q
        prev[q] = p
        for j in (p, q):
            if j != 0 and j != n - 1:
                area[j] = tri(prev[j], j, nxt[j])
                heapq.heappush(heap, (area[j], j))
    return [pts[i] for i in range(n) if alive[i]]


def drop_collinear(pts: list, min_keep: int, grid: Grid) -> list:
    """What `vw` does first, at once: drops the vertices that are collinear with their neighbours, in index order, while more than
    `min_keep` are left. Their triangles have area 0 (and stay 0 as neighbours go), so the heap takes them first, by index; the triangle
    is the segment between two vertices of the same wall, where no other wall has a vertex, so the guard never blocks them."""
    n = len(pts)
    room = n - min_keep
    if room <= 0:
        return list(pts)
    out = [pts[0]]
    for i in range(1, n - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        if room > 0 and (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) == 0:
            grid.cnt[b[1] * grid.vw + b[0]] -= 1
            room -= 1
        else:
            out.append(b)
    out.append(pts[-1])
    return out


def simplify_coverage(t: Traced, tolerance: float) -> list[tuple[int, list[Poly]]]:
    """label id -> polygons with every wall simplified once (shared-edge aware VW with a topology guard, area tolerance tolerance^2)"""
    w, h = t.w, t.h
    # region of a pixel: its component, 0 background, -1 outside the image
    region = np.full((h + 2, w + 2), -1, np.int32)
    region[1:-1, 1:-1] = t.comp
    # a vertex is a node when 3 or 4 different regions meet there, or two meet diagonally: [h + 1, w + 1]
    r0, r1, r2, r3 = region[:-1, :-1], region[:-1, 1:], region[1:, 1:], region[1:, :-1]
    distinct = 1 + (r1 != r0) + ((r2 != r0) & (r2 != r1)) + ((r3 != r0) & (r3 != r1) & (r3 != r2))
    node = (distinct >= 3) | ((distinct == 2) & (r0 == r2) & (r1 == r3))
    tol2 = tolerance * tolerance
    # 1. the walls: each ring cut at its nodes; a wall is stored once, in the direction where the smaller component is on the right
    #    (key: its first edge in that direction); rings refer to them as (wall, reversed)
    index: dict = {}
    walls: list[tuple[list, bool]] = []  # (vertices, closed)
    ring_walls: list[list[tuple[int, bool]]] = []
    for r in t.rings:
        v = r.verts
        n = len(v)

        def other(i: int) -> int:  # the region left of the edge leaving vertex i
            a, b = v[i], v[(i + 1) % n]
            d = {(1, 0): 0, (0, 1): 1, (-1, 0): 2}.get((b[0] - a[0], b[1] - a[1]), 3)
            py, px = a[1] + SIDE[d][0], a[0] + SIDE[d][1]
            return int(region[py - DX[d] + 1, px + DY[d] + 1])

        va = np.asarray(v)
        nodes = np.nonzero(node[va[:, 1], va[:, 0]])[0].tolist()
        lst: list[tuple[int, bool]] = []

        def add(seq: list, o: int, closed: bool) -> None:
            flip = 0 < o < r.comp
            if flip:
                seq.reverse()
            if closed:  # canonical start: the smallest vertex
                seq.pop()
                s = min(range(len(seq)), key=lambda i: (seq[i][1], seq[i][0]))
                seq[:] = seq[s:] + seq[:s]
                seq.append(seq[0])
            key = (seq[0], seq[1])
            if key not in index:
                walls.append((seq, closed))
                index[key] = len(walls) - 1
            lst.append((index[key], flip))

        if not nodes:
            add(v + [v[0]], other(0), True)
        else:
            for k in range(len(nodes)):
                a, b = nodes[k], nodes[(k + 1) % len(nodes)]
                length = (b - a) % n or n
                add([v[(a + j) % n] for j in range(length + 1)], other(a), False)
        ring_walls.append(lst)
    # 2. simplify every wall once
    grid = Grid(w + 1, h + 1)
    for pts, closed in walls:
        for p in pts[: len(pts) - 1 if closed else len(pts)]:
            grid.cnt[p[1] * (w + 1) + p[0]] += 1

    # walls that join the same two nodes must not both become the straight segment between them: they keep a middle vertex
    def ends(pts: list) -> tuple:
        a, b = pts[0], pts[-1]
        return (min(a, b), max(a, b))

    pair_count: dict = {}
    for pts, closed in walls:
        if not closed:
            pair_count[ends(pts)] = pair_count.get(ends(pts), 0) + 1
    simple = []
    for pts, closed in walls:
        keep = 4 if closed or pts[0] == pts[-1] else 3 if pair_count[ends(pts)] > 1 else 2
        simple.append(vw(pts, tol2, keep, grid))
    # 3. the rings from their walls
    ncomp = len(t.comp_label)
    per_comp: list[Poly] = [[] for _ in range(ncomp)]
    holes: list[list[Ring]] = [[] for _ in range(ncomp)]
    for r, lst in zip(t.rings, ring_walls):
        out: list = []
        for i, flip in lst:
            s = simple[i][::-1] if flip else list(simple[i])
            s.pop()
            out.extend(s)
        ring = close(out)
        if len(ring) < 4 or abs(ring_area(ring)) < 1e-9:
            ring = close(corners(r.verts))  # collapsed: keep it unsimplified
        if r.outer:
            per_comp[r.comp].insert(0, ring)
        else:
            holes[r.comp].append(ring)
    return gather(t, per_comp, holes)


def ring_area(r: Ring) -> float:
    s = 0.0
    for p, q in zip(r, r[1:]):
        s += p[0] * q[1] - q[0] * p[1]
    return s / 2.0
