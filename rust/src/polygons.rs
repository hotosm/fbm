//! Label map -> polygons in pixel coordinates (x right, y down, pixel (r, c) covers [c, c+1] x [r, r+1]).
//!
//! `trace` + `polygons`: what rasterio.features.shapes(labels, mask=labels > 0) gives (GDAL polygonize, 4-connected): one
//! polygon per 4-connected component of equal ids, pixel-edge vertices (corners only), holes included. Where a component
//! touches itself diagonally the ring takes the outer turn, so (like GDAL) it becomes an exterior plus a hole touching it at
//! that point instead of a self-touching ring.
//! `simplify_coverage`: shared-edge aware Visvalingam-Whyatt on that coverage. Rings are cut into walls at nodes (vertices
//! where 3+ regions meet, or two meet diagonally); each wall is simplified once and used by both sides, so neighbours stay
//! gap-free and overlap-free. As GEOS coverage_simplify (TPVW) the tolerance is a distance, vertices whose effective triangle
//! area is < tolerance^2 are removed, and a vertex is kept when another live vertex lies in the triangle it would cut off.

use std::collections::{BinaryHeap, HashMap};

pub type Ring = Vec<[f64; 2]>; // closed: first == last
pub type Poly = Vec<Ring>; // exterior, then holes

// directions E, S, W, N (y down); a right turn is +1
const DX: [i32; 4] = [1, 0, -1, 0];
const DY: [i32; 4] = [0, 1, 0, -1];

pub struct Traced {
    pub w: usize,
    pub h: usize,
    pub comp: Vec<i32>,         // 4-connected component per pixel, 0 = background
    pub comp_label: Vec<i32>,   // component -> label id (index 0 unused)
    pub rings: Vec<TRing>,      // all rings, unit-step vertices
}

pub struct TRing {
    pub comp: i32,
    pub verts: Vec<(i32, i32)>, // unit steps, open (the start is not repeated)
    pub outer: bool,
}

fn components4(labels: &[i32], h: usize, w: usize) -> (Vec<i32>, Vec<i32>) {
    let mut comp = vec![0i32; h * w];
    let mut comp_label = vec![0i32];
    let mut stack = Vec::new();
    for i in 0..h * w {
        if labels[i] <= 0 || comp[i] != 0 {
            continue;
        }
        let c = comp_label.len() as i32;
        comp_label.push(labels[i]);
        comp[i] = c;
        stack.push(i);
        while let Some(p) = stack.pop() {
            let (y, x) = (p / w, p % w);
            let mut visit = |q: usize| {
                if comp[q] == 0 && labels[q] == labels[i] {
                    comp[q] = c;
                    stack.push(q);
                }
            };
            if x > 0 { visit(p - 1); }
            if x + 1 < w { visit(p + 1); }
            if y > 0 { visit(p - w); }
            if y + 1 < h { visit(p + w); }
        }
    }
    (comp, comp_label)
}

pub fn trace(labels: &[i32], h: usize, w: usize) -> Traced {
    let (comp, comp_label) = components4(labels, h, w);
    let cat = |y: i32, x: i32| -> i32 {
        if y < 0 || x < 0 || y >= h as i32 || x >= w as i32 { 0 } else { comp[y as usize * w + x as usize] }
    };
    // the pixel whose side is the edge leaving vertex (x, y) in direction d (that pixel is on the right of the edge)
    let side_pixel = |x: i32, y: i32, d: usize| -> (i32, i32) {
        match d {
            0 => (y, x),         // E: top side of pixel (y, x)
            1 => (y, x - 1),     // S: right side of (y, x-1)
            2 => (y - 1, x - 1), // W: bottom side of (y-1, x-1)
            _ => (y - 1, x),     // N: left side of (y-1, x)
        }
    };
    // the edge exists for component c when its pixel is c and the pixel across (to the left) is not
    let edge = |x: i32, y: i32, d: usize, c: i32| -> bool {
        let (py, px) = side_pixel(x, y, d);
        if cat(py, px) != c {
            return false;
        }
        // across: the left of the direction of travel
        let (ly, lx) = (py - DX[d], px + DY[d]);
        cat(ly, lx) != c
    };
    let vw = w + 1;
    let mut used = vec![0u8; (h + 1) * vw];
    let mut rings = Vec::new();
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let c = cat(y, x);
            if c == 0 || used[y as usize * vw + x as usize] & 1 != 0 || !edge(x, y, 0, c) {
                continue;
            }
            let (sx, sy) = (x, y);
            let (mut cx, mut cy, mut d) = (x, y, 0usize);
            let mut verts = Vec::new();
            let mut area2: i64 = 0;
            loop {
                used[cy as usize * vw + cx as usize] |= 1 << d;
                verts.push((cx, cy));
                let (nx, ny) = (cx + DX[d], cy + DY[d]);
                area2 += (cx as i64) * (ny as i64) - (nx as i64) * (cy as i64);
                cx = nx;
                cy = ny;
                let nd = [(d + 3) % 4, d, (d + 1) % 4].into_iter().find(|&nd| edge(cx, cy, nd, c)).expect("broken ring");
                if cx == sx && cy == sy && nd == 0 {
                    break;
                }
                d = nd;
            }
            rings.push(TRing { comp: c, verts, outer: area2 > 0 });
        }
    }
    Traced { w, h, comp, comp_label, rings }
}

fn corners(v: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let n = v.len();
    (0..n)
        .filter(|&i| {
            let (a, b, c) = (v[(i + n - 1) % n], v[i], v[(i + 1) % n]);
            (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0) != 0
        })
        .map(|i| v[i])
        .collect()
}

fn close(v: impl Iterator<Item = [f64; 2]>) -> Ring {
    let mut r: Ring = v.collect();
    if let Some(&f) = r.first() {
        r.push(f);
    }
    r
}

/// label id -> its polygons (exterior + holes, corner vertices only), ids ascending
pub fn polygons(t: &Traced) -> Vec<(i32, Vec<Poly>)> {
    let mut by_label: std::collections::BTreeMap<i32, Vec<Poly>> = Default::default();
    for (c, p) in per_component(t).into_iter().enumerate().skip(1) {
        if !p.is_empty() && p[0].len() >= 4 {
            by_label.entry(t.comp_label[c]).or_default().push(p);
        }
    }
    by_label.into_iter().collect()
}

/// component -> its polygon (exterior, then holes; corner vertices only), index 0 unused
pub fn per_component(t: &Traced) -> Vec<Poly> {
    let ncomp = t.comp_label.len();
    let mut per_comp: Vec<Poly> = vec![Vec::new(); ncomp];
    let mut holes: Vec<Vec<Ring>> = vec![Vec::new(); ncomp];
    for r in &t.rings {
        let ring = close(corners(&r.verts).into_iter().map(|(x, y)| [x as f64, y as f64]));
        if r.outer {
            per_comp[r.comp as usize].insert(0, ring);
        } else {
            holes[r.comp as usize].push(ring);
        }
    }
    for (c, hs) in holes.into_iter().enumerate() {
        per_comp[c].extend(hs);
    }
    per_comp
}

fn gather(t: &Traced, mut per_comp: Vec<Poly>, holes: Vec<Vec<Ring>>) -> Vec<(i32, Vec<Poly>)> {
    let mut by_label: std::collections::BTreeMap<i32, Vec<Poly>> = Default::default();
    for (c, hs) in holes.into_iter().enumerate() {
        per_comp[c].extend(hs);
    }
    for (c, p) in per_comp.into_iter().enumerate().skip(1) {
        if !p.is_empty() && p[0].len() >= 4 {
            by_label.entry(t.comp_label[c]).or_default().push(p);
        }
    }
    by_label.into_iter().collect()
}

/// Alive vertex counts on the (w+1) x (h+1) vertex grid, for the topology guard.
struct Grid {
    vw: i32,
    vh: i32,
    cnt: Vec<u16>,
}

/// Visvalingam-Whyatt on a chain with fixed ends: drop the vertex of the smallest triangle while it is < area_tol, keeping at
/// least `min_keep` vertices. Topology guard (as GEOS/JTS TPVW): a vertex is not dropped when any live vertex of any wall lies
/// in (or on) the triangle it would cut off, so walls never cross.
fn vw(pts: &[(i32, i32)], area_tol: f64, min_keep: usize, grid: &mut Grid) -> Vec<(i32, i32)> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut next: Vec<usize> = (0..n).map(|i| i + 1).collect();
    let mut alive = vec![true; n];
    let tri = |a: usize, b: usize, c: usize| -> f64 {
        let (p, q, r) = (pts[a], pts[b], pts[c]);
        (((q.0 - p.0) as f64) * ((r.1 - p.1) as f64) - ((q.1 - p.1) as f64) * ((r.0 - p.0) as f64)).abs() / 2.0
    };
    #[derive(PartialEq)]
    struct E(f64, usize);
    impl Eq for E {}
    impl PartialOrd for E {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(o)) }
    }
    impl Ord for E {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            o.0.partial_cmp(&self.0).unwrap().then(o.1.cmp(&self.1)) // min-heap on area, then index
        }
    }
    let mut area = vec![0f64; n];
    let mut heap = BinaryHeap::new();
    for i in 1..n - 1 {
        area[i] = tri(i - 1, i, i + 1);
        heap.push(E(area[i], i));
    }
    let mut left = n;
    while let Some(E(ar, i)) = heap.pop() {
        if !alive[i] || ar != area[i] {
            continue;
        }
        if ar >= area_tol || left <= min_keep {
            break;
        }
        let (p, q) = (prev[i], next[i]);
        let (a, b, c) = (pts[p], pts[i], pts[q]);
        let (x0, x1) = (a.0.min(b.0).min(c.0).max(0), a.0.max(b.0).max(c.0).min(grid.vw - 1));
        let (y0, y1) = (a.1.min(b.1).min(c.1).max(0), a.1.max(b.1).max(c.1).min(grid.vh - 1));
        let mut blocked = false;
        'scan: for y in y0..=y1 {
            for x in x0..=x1 {
                let z = (x, y);
                if z == a || z == b || z == c || grid.cnt[(y * grid.vw + x) as usize] == 0 {
                    continue;
                }
                let sd = |u: (i32, i32), v: (i32, i32)| ((v.0 - u.0) as i64) * ((z.1 - u.1) as i64) - ((v.1 - u.1) as i64) * ((z.0 - u.0) as i64);
                let (d1, d2, d3) = (sd(a, b), sd(b, c), sd(c, a));
                if !((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0)) {
                    blocked = true;
                    break 'scan;
                }
            }
        }
        if blocked {
            continue;
        }
        alive[i] = false;
        grid.cnt[(b.1 * grid.vw + b.0) as usize] -= 1;
        left -= 1;
        next[p] = q;
        prev[q] = p;
        for j in [p, q] {
            if j != 0 && j != n - 1 {
                area[j] = tri(prev[j], j, next[j]);
                heap.push(E(area[j], j));
            }
        }
    }
    (0..n).filter(|&i| alive[i]).map(|i| pts[i]).collect()
}

/// label id -> polygons with every wall simplified once (shared-edge aware VW with a topology guard, area tolerance tolerance^2)
pub fn simplify_coverage(t: &Traced, tolerance: f64) -> Vec<(i32, Vec<Poly>)> {
    let (w, h) = (t.w as i32, t.h as i32);
    // region of a pixel: its component, 0 background, -1 outside the image
    let region = |y: i32, x: i32| -> i32 {
        if y < 0 || x < 0 || y >= h || x >= w { -1 } else { t.comp[(y * w + x) as usize] }
    };
    // a vertex is a node when 3 or 4 different regions meet there, or two meet diagonally
    let is_node = |x: i32, y: i32| -> bool {
        let r = [region(y - 1, x - 1), region(y - 1, x), region(y, x), region(y, x - 1)];
        let mut u = r.to_vec();
        u.sort();
        u.dedup();
        u.len() >= 3 || (u.len() == 2 && r[0] == r[2] && r[1] == r[3])
    };
    let tol2 = tolerance * tolerance;
    // 1. the walls: each ring cut at its nodes; a wall is stored once, in the direction where the smaller component is on the
    //    right (key: its first edge in that direction); rings refer to them as (wall, reversed)
    let mut index: HashMap<((i32, i32), (i32, i32)), usize> = HashMap::new();
    let mut walls: Vec<(Vec<(i32, i32)>, bool)> = Vec::new(); // (vertices, closed)
    let mut ring_walls: Vec<Vec<(usize, bool)>> = Vec::with_capacity(t.rings.len());
    for r in &t.rings {
        let v = &r.verts;
        let n = v.len();
        let other = |i: usize| -> i32 {
            // the region left of the edge leaving vertex i
            let (a, b) = (v[i], v[(i + 1) % n]);
            let d = match (b.0 - a.0, b.1 - a.1) { (1, 0) => 0, (0, 1) => 1, (-1, 0) => 2, _ => 3 };
            let (py, px) = match d { 0 => (a.1, a.0), 1 => (a.1, a.0 - 1), 2 => (a.1 - 1, a.0 - 1), _ => (a.1 - 1, a.0) };
            region(py - DX[d], px + DY[d])
        };
        let nodes: Vec<usize> = (0..n).filter(|&i| is_node(v[i].0, v[i].1)).collect();
        let mut list = Vec::new();
        let mut add = |mut seq: Vec<(i32, i32)>, o: i32, closed: bool| {
            let flip = o > 0 && o < r.comp;
            if flip {
                seq.reverse();
            }
            if closed {
                // canonical start: the smallest vertex
                seq.pop();
                let s = (0..seq.len()).min_by_key(|&i| (seq[i].1, seq[i].0)).unwrap();
                seq.rotate_left(s);
                seq.push(seq[0]);
            }
            let key = (seq[0], seq[1]);
            let id = *index.entry(key).or_insert_with(|| {
                walls.push((seq, closed));
                walls.len() - 1
            });
            list.push((id, flip));
        };
        if nodes.is_empty() {
            let mut seq = v.clone();
            seq.push(v[0]);
            add(seq, other(0), true);
        } else {
            for k in 0..nodes.len() {
                let (a, b) = (nodes[k], nodes[(k + 1) % nodes.len()]);
                let len = match (b + n - a) % n { 0 => n, l => l };
                add((0..=len).map(|j| v[(a + j) % n]).collect(), other(a), false);
            }
        }
        ring_walls.push(list);
    }
    // 2. simplify every wall once
    let mut grid = Grid { vw: w + 1, vh: h + 1, cnt: vec![0; ((w + 1) * (h + 1)) as usize] };
    for (pts, closed) in &walls {
        let m = if *closed { pts.len() - 1 } else { pts.len() };
        for p in &pts[..m] {
            let c = &mut grid.cnt[(p.1 * (w + 1) + p.0) as usize];
            *c = c.saturating_add(1);
        }
    }
    // walls that join the same two nodes must not both become the straight segment between them: they keep a middle vertex
    let ends = |pts: &Vec<(i32, i32)>| { let (a, b) = (pts[0], *pts.last().unwrap()); (a.min(b), a.max(b)) };
    let mut pair_count: HashMap<((i32, i32), (i32, i32)), u32> = HashMap::new();
    for (pts, closed) in &walls {
        if !closed {
            *pair_count.entry(ends(pts)).or_default() += 1;
        }
    }
    let simple: Vec<Vec<(i32, i32)>> = walls
        .iter()
        .map(|(pts, closed)| {
            let keep = if *closed || pts[0] == *pts.last().unwrap() { 4 } else if pair_count[&ends(pts)] > 1 { 3 } else { 2 };
            vw(pts, tol2, keep, &mut grid)
        })
        .collect();
    // 3. the rings from their walls
    let ncomp = t.comp_label.len();
    let mut per_comp: Vec<Poly> = vec![Vec::new(); ncomp];
    let mut holes: Vec<Vec<Ring>> = vec![Vec::new(); ncomp];
    for (r, list) in t.rings.iter().zip(&ring_walls) {
        let mut out: Vec<(i32, i32)> = Vec::new();
        for &(id, flip) in list {
            let mut s = simple[id].clone();
            if flip {
                s.reverse();
            }
            s.pop();
            out.extend(s);
        }
        let mut ring = close(out.iter().map(|&(x, y)| [x as f64, y as f64]));
        if ring.len() < 4 || ring_area(&ring).abs() < 1e-9 {
            ring = close(corners(&r.verts).into_iter().map(|(x, y)| [x as f64, y as f64])); // collapsed: keep it unsimplified
        }
        if r.outer {
            per_comp[r.comp as usize].insert(0, ring);
        } else {
            holes[r.comp as usize].push(ring);
        }
    }
    gather(t, per_comp, holes)
}

pub fn ring_area(r: &Ring) -> f64 {
    r.windows(2).map(|p| p[0][0] * p[1][1] - p[1][0] * p[0][1]).sum::<f64>() / 2.0
}

/// GeoJSON-like FeatureCollection, pixel coordinates, each feature a MultiPolygon with properties.id
pub fn to_geojson(polys: &[(i32, Vec<Poly>)]) -> String {
    use std::fmt::Write;
    let mut s = String::from("{\"type\":\"FeatureCollection\",\"features\":[");
    for (k, (id, ps)) in polys.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        write!(s, "{{\"type\":\"Feature\",\"properties\":{{\"id\":{id}}},\"geometry\":{{\"type\":\"MultiPolygon\",\"coordinates\":[").unwrap();
        for (i, p) in ps.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push('[');
            for (j, r) in p.iter().enumerate() {
                if j > 0 { s.push(','); }
                s.push('[');
                for (m, c) in r.iter().enumerate() {
                    if m > 0 { s.push(','); }
                    write!(s, "[{},{}]", c[0], c[1]).unwrap();
                }
                s.push(']');
            }
            s.push(']');
        }
        s.push_str("]}}");
    }
    s.push_str("]}");
    s
}
