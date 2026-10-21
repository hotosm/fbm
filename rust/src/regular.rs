//! Regular outlines for a label map: sub-pixel walls, simplified, edges snapped square to each building's axis; round huts stay round.
//!
//! The recipe of src/predictions/regular.py (T5 of outputs/watershed_regular), ported with a few simplifications:
//!
//! 1. Each instance's indicator is blurred (`sigma`), upsampled `up` times and the argmax against a 0.5 background taken. Its outlines
//!    are an exact sub-pixel coverage: touching neighbours share their wall vertices. Pieces under `min_area` are dropped.
//! 2. Round instances (circularity >= `round_circ` and area / minimum rotated rectangle <= `round_rect`) become a `round_n`-gon of
//!    the ellipse with their second moments (regular.py: cv2.fitEllipse on the outline) when it has IoU >= `round_fit` with the
//!    outline; else they are squared like the rest.
//! 3. The rest: the coverage simplification of polygons.rs (shared-edge aware Visvalingam-Whyatt; regular.py: GEOS
//!    coverage_simplify) at `tolerance`, then every edge within `snap_deg` of the polygon's main axis or its perpendicular is made
//!    exactly parallel to it, runs of diagonal edges shorter than `chamfer` px at a corner are dropped, and corners are re-intersected.
//!    A snap that moves a corner more than `max_move` px, changes the area by > 15 % or the shape by > 30 % is not taken.
//! 4. Overlaps are removed, round huts first, then larger first.
//!
//! Lengths are px of a 512-px tile and scaled to the label map's grid. Coordinates are pixels, x right, y down.

use std::f64::consts::PI;

use geo::{Area, BooleanOps, BoundingRect, Coord, Intersects, LineString, MinimumRotatedRect, MultiPolygon, Polygon, Rect, Simplify, Validation};

use crate::polygons::{keep_components, per_component, simplify_coverage, trace, Poly};

const REFERENCE_GRID: f64 = 512.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub sigma: f64,
    pub up: usize,
    pub tolerance: f64,
    pub snap_deg: f64,
    pub chamfer: f64,
    pub max_move: f64,
    pub round_circ: f64,
    pub round_rect: f64,
    pub round_fit: f64,
    pub round_n: usize,
    pub min_area: f64, // px²: smaller pieces are dropped
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            sigma: 1.0,
            up: 4,
            tolerance: 6.0,
            snap_deg: 25.0,
            chamfer: 6.0,
            max_move: 3.0,
            round_circ: 0.85,
            round_rect: 0.84,
            round_fit: 0.9,
            round_n: 16,
            min_area: 4.0,
        }
    }
}

impl Settings {
    pub fn scaled(&self, grid: usize) -> Settings {
        let f = grid as f64 / REFERENCE_GRID;
        Settings {
            sigma: self.sigma * f,
            tolerance: self.tolerance * f,
            chamfer: self.chamfer * f,
            max_move: self.max_move * f,
            min_area: self.min_area * f * f,
            ..*self
        }
    }
}

/// Instance id -> its regular outline in pixel coordinates, ids of instances that vanish left out. `labels` is [h, w], 0 = background.
pub fn outlines(labels: &[i32], h: usize, w: usize, settings: &Settings) -> Vec<(i32, MultiPolygon<f64>)> {
    let s = settings.scaled(h);
    let up = s.up.max(1);
    let n = labels.iter().copied().max().unwrap_or(0).max(0) as usize;
    if n == 0 {
        return Vec::new();
    }
    // 1. the sub-pixel cover, its 4-connected pieces, the ones big enough
    let (hu, wu) = (h * up, w * up);
    let arg = cover(labels, h, w, n, &s);
    let t = trace(&arg, hu, wu);
    let ncomp = t.comp_label.len();
    let mut count = vec![0usize; ncomp];
    for &c in &t.comp {
        count[c as usize] += 1;
    }
    let sub = (up * up) as f64;
    let min_px = (2.0 / up as f64).max(s.min_area);
    let kept: Vec<bool> = (0..ncomp).map(|c| c > 0 && count[c] as f64 / sub >= min_px).collect();
    let polys = per_component(&t);
    let mut pieces: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for c in 1..ncomp {
        if kept[c] && polys[c].first().is_some_and(|r| r.len() >= 4) {
            pieces[t.comp_label[c] as usize].push(c);
        }
    }
    let area = |k: usize| pieces[k].iter().map(|&c| count[c]).sum::<usize>();
    let mut ids: Vec<usize> = (1..=n).filter(|&k| !pieces[k].is_empty()).collect();
    ids.sort_by_key(|&k| (std::cmp::Reverse(area(k)), k));

    // 2. round huts
    let scale = 1.0 / up as f64;
    let mut round = vec![false; n + 1];
    let mut huts: Vec<(usize, MultiPolygon<f64>)> = Vec::new();
    for &k in &ids {
        if let [c] = pieces[k][..] {
            let g = to_polygon(&polys[c], scale);
            if let Some(e) = is_round(&g, &s).then(|| ellipse(&g, &s)).flatten() {
                round[k] = true;
                huts.push((k, MultiPolygon::new(vec![e])));
            }
        }
    }
    // 3. the rest: one coverage, simplified, then each piece squared
    //    (the trace of the cover with the other pieces blanked, taken from `t` instead of traced again)
    let rest: Vec<bool> = (0..ncomp).map(|c| kept[c] && !round[t.comp_label[c] as usize]).collect();
    #[cfg(debug_assertions)]
    let rest_arg: Vec<i32> = t.comp.iter().map(|&c| if rest[c as usize] { t.comp_label[c as usize] } else { 0 }).collect();
    let rest_t = keep_components(t, &rest);
    #[cfg(debug_assertions)]
    assert!(rest_t == trace(&rest_arg, hu, wu), "keep_components differs from the trace");
    let simple = simplify_coverage(&rest_t, s.tolerance * up as f64);
    let mut squared: Vec<(usize, MultiPolygon<f64>)> = simple
        .into_iter()
        .map(|(k, ps)| {
            let parts: Vec<MultiPolygon<f64>> = ps.iter().map(|p| snap(&to_polygon(p, scale), &s)).collect();
            (k as usize, union_all(parts))
        })
        .collect();
    squared.sort_by(|a, b| b.1.unsigned_area().total_cmp(&a.1.unsigned_area()).then(a.0.cmp(&b.0)));
    // 4. no overlaps
    let order: Vec<(usize, MultiPolygon<f64>)> = huts.into_iter().chain(squared).collect();
    let resolved = resolve(order.iter().map(|(_, g)| g.clone()).collect(), s.min_area);
    order.into_iter().zip(resolved).filter_map(|((k, _), g)| g.map(|g| (k as i32, g))).collect()
}

/// The argmax of the blurred, upsampled indicators against a 0.5 background, [h * up, w * up]: an exact sub-pixel coverage.
fn cover(labels: &[i32], h: usize, w: usize, n: usize, s: &Settings) -> Vec<i32> {
    let up = s.up.max(1);
    let (hu, wu) = (h * up, w * up);
    let mut best = vec![0.5f32; hu * wu];
    let mut arg = vec![0i32; hu * wu];
    // bounding boxes (r0, r1, c0, c1), exclusive ends
    let mut bb = vec![(usize::MAX, 0usize, usize::MAX, 0usize); n + 1];
    for r in 0..h {
        for c in 0..w {
            let k = labels[r * w + c];
            if k > 0 {
                let b = &mut bb[k as usize];
                *b = (b.0.min(r), b.1.max(r + 1), b.2.min(c), b.3.max(c + 1));
            }
        }
    }
    let pad = (3.0 * s.sigma).ceil() as usize + 2;
    let kernel = gaussian_kernel(s.sigma);
    for k in 1..=n {
        let (r0, r1, c0, c1) = bb[k];
        if r0 == usize::MAX {
            continue;
        }
        let (r0, r1, c0, c1) = (r0.saturating_sub(pad), (r1 + pad).min(h), c0.saturating_sub(pad), (c1 + pad).min(w));
        let (hh, ww) = (r1 - r0, c1 - c0);
        let mut m = vec![0f32; hh * ww];
        for r in 0..hh {
            for c in 0..ww {
                m[r * ww + c] = (labels[(r0 + r) * w + c0 + c] == k as i32) as u8 as f32;
            }
        }
        let soft = if kernel.len() > 1 { blur(&m, hh, ww, &kernel) } else { m };
        let v = upsample(&soft, hh, ww, up);
        let wwu = ww * up;
        for r in 0..hh * up {
            let row = (r0 * up + r) * wu + c0 * up;
            for c in 0..wwu {
                let x = v[r * wwu + c];
                if x > best[row + c] {
                    best[row + c] = x;
                    arg[row + c] = k as i32;
                }
            }
        }
    }
    arg
}

/// scipy.ndimage.gaussian_filter's kernel: radius int(4 sigma + 0.5)
fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return vec![1.0];
    }
    let r = (4.0 * sigma + 0.5) as i64;
    let k: Vec<f64> = (-r..=r).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()).collect();
    let sum: f64 = k.iter().sum();
    k.into_iter().map(|v| v / sum).collect()
}

/// scipy's mode "reflect" (d c b a | a b c d | d c b a)
fn reflect(i: i64, n: usize) -> usize {
    let n = n as i64;
    let m = i.rem_euclid(2 * n);
    (if m >= n { 2 * n - 1 - m } else { m }) as usize
}

/// separable blur, rows then columns, as scipy.ndimage.gaussian_filter
fn blur(m: &[f32], h: usize, w: usize, k: &[f64]) -> Vec<f32> {
    let r = (k.len() / 2) as i64;
    let mut a = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            a[y * w + x] = k.iter().enumerate().map(|(j, &kj)| kj * m[reflect(y as i64 + j as i64 - r, h) * w + x] as f64).sum::<f64>() as f32;
        }
    }
    let mut b = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            b[y * w + x] = k.iter().enumerate().map(|(j, &kj)| kj * a[y * w + reflect(x as i64 + j as i64 - r, w)] as f64).sum::<f64>() as f32;
        }
    }
    b
}

/// pixel-centre aligned bilinear upsampling by `up`, edges held (scipy map_coordinates order 1, mode "nearest")
fn upsample(m: &[f32], h: usize, w: usize, up: usize) -> Vec<f32> {
    let taps = |n: usize| -> Vec<(usize, usize, f32)> {
        (0..n * up)
            .map(|i| {
                let c = (i as f64 + 0.5) / up as f64 - 0.5;
                let f = c.floor();
                let i0 = (f as i64).clamp(0, n as i64 - 1) as usize;
                let i1 = (f as i64 + 1).clamp(0, n as i64 - 1) as usize;
                (i0, i1, (c - f) as f32)
            })
            .collect()
    };
    let (tx, ty) = (taps(w), taps(h));
    let wu = w * up;
    let mut rows = vec![0f32; h * wu];
    for y in 0..h {
        for (x, &(i0, i1, f)) in tx.iter().enumerate() {
            rows[y * wu + x] = m[y * w + i0] * (1.0 - f) + m[y * w + i1] * f;
        }
    }
    let mut out = vec![0f32; h * up * wu];
    for (y, &(i0, i1, f)) in ty.iter().enumerate() {
        for x in 0..wu {
            out[y * wu + x] = rows[i0 * wu + x] * (1.0 - f) + rows[i1 * wu + x] * f;
        }
    }
    out
}

fn to_polygon(p: &Poly, scale: f64) -> Polygon<f64> {
    let ring = |r: &Vec<[f64; 2]>| LineString::from(r.iter().map(|c| Coord { x: c[0] * scale, y: c[1] * scale }).collect::<Vec<_>>());
    Polygon::new(ring(&p[0]), p[1..].iter().map(ring).collect())
}

/// the geometry with its self-intersections resolved (even-odd), as shapely.make_valid does for a bowtie
pub fn make_valid(g: &MultiPolygon<f64>) -> MultiPolygon<f64> {
    if g.0.is_empty() {
        return g.clone();
    }
    g.union(&MultiPolygon::<f64>::new(Vec::new()))
}

fn union_all(mut parts: Vec<MultiPolygon<f64>>) -> MultiPolygon<f64> {
    match parts.len() {
        0 => MultiPolygon::new(Vec::new()),
        1 => parts.pop().unwrap(),
        _ => parts.into_iter().reduce(|a, b| a.union(&b)).unwrap(),
    }
}

/// Each geometry minus the ones placed before it, as its polygon parts >= min_area (None when nothing is left).
fn resolve(geoms: Vec<MultiPolygon<f64>>, min_area: f64) -> Vec<Option<MultiPolygon<f64>>> {
    let mut placed: Vec<(MultiPolygon<f64>, Rect<f64>)> = Vec::new();
    let mut out = Vec::with_capacity(geoms.len());
    for g in geoms {
        let mut g = make_valid(&g);
        if let Some(bb) = g.bounding_rect() {
            for (p, pb) in &placed {
                if bb.intersects(pb) && g.intersects(p) {
                    g = g.difference(p);
                }
            }
        }
        let parts: Vec<Polygon<f64>> = g.0.into_iter().filter(|p| p.unsigned_area() >= min_area).collect();
        if parts.is_empty() {
            out.push(None);
            continue;
        }
        let g = MultiPolygon::new(parts);
        placed.push((g.clone(), g.bounding_rect().unwrap()));
        out.push(Some(g));
    }
    out
}

fn ring_length(r: &LineString<f64>) -> f64 {
    r.0.windows(2).map(|p| (p[1].x - p[0].x).hypot(p[1].y - p[0].y)).sum()
}

fn perimeter(p: &Polygon<f64>) -> f64 {
    ring_length(p.exterior()) + p.interiors().iter().map(ring_length).sum::<f64>()
}

fn is_round(g: &Polygon<f64>, s: &Settings) -> bool {
    let a = g.unsigned_area();
    if a < s.min_area {
        return false;
    }
    let q = g.simplify(0.3 * s.up as f64 / 4.0); // the 1/up px staircase of the cover outline inflates the perimeter
    let circularity = 4.0 * PI * q.unsigned_area() / perimeter(&q).max(1e-9).powi(2);
    let rect = g.minimum_rotated_rect().map_or(0.0, |r| r.unsigned_area());
    circularity >= s.round_circ && a / rect.max(1e-9) <= s.round_rect
}

/// The ellipse with the outline's area moments, as a round_n-gon, if it fits the outline (IoU >= round_fit).
fn ellipse(g: &Polygon<f64>, s: &Settings) -> Option<Polygon<f64>> {
    let e = moment_ellipse(g.exterior(), s.round_n)?;
    let gm = MultiPolygon::new(vec![g.clone()]);
    let union = e.union(&gm).unsigned_area();
    (e.is_valid() && union > 0.0 && e.intersection(&gm).unsigned_area() / union >= s.round_fit).then_some(e)
}

/// The ellipse whose area and second moments are those of the ring's region (a disc's own), as an n-gon.
fn moment_ellipse(r: &LineString<f64>, n: usize) -> Option<Polygon<f64>> {
    if r.0.len() < 6 {
        return None;
    }
    let (mut a, mut cx, mut cy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in r.0.windows(2) {
        let (x0, y0, x1, y1) = (p[0].x, p[0].y, p[1].x, p[1].y);
        let cr = x0 * y1 - x1 * y0;
        a += cr;
        cx += (x0 + x1) * cr;
        cy += (y0 + y1) * cr;
        sxx += (x0 * x0 + x0 * x1 + x1 * x1) * cr;
        syy += (y0 * y0 + y0 * y1 + y1 * y1) * cr;
        sxy += (x0 * y1 + 2.0 * x0 * y0 + 2.0 * x1 * y1 + x1 * y0) * cr;
    }
    a /= 2.0;
    if a.abs() < 1e-9 {
        return None;
    }
    let (cx, cy) = (cx / (6.0 * a), cy / (6.0 * a));
    let mxx = sxx / (12.0 * a) - cx * cx;
    let myy = syy / (12.0 * a) - cy * cy;
    let mxy = sxy / (24.0 * a) - cx * cy;
    let mean = (mxx + myy) / 2.0;
    let d = (((mxx - myy) / 2.0).powi(2) + mxy * mxy).sqrt();
    let (l1, l2) = (mean + d, mean - d);
    if l2 <= 0.0 {
        return None;
    }
    let (ea, eb) = (2.0 * l1.sqrt(), 2.0 * l2.sqrt()); // a solid ellipse's variance along a semi-axis is axis² / 4
    let th = 0.5 * (2.0 * mxy).atan2(mxx - myy);
    let (ct, st) = (th.cos(), th.sin());
    let mut pts: Vec<Coord<f64>> = (0..n)
        .map(|i| {
            let t = 2.0 * PI * i as f64 / n as f64;
            let (u, v) = (ea * t.cos(), eb * t.sin());
            Coord { x: cx + u * ct - v * st, y: cy + u * st + v * ct }
        })
        .collect();
    pts.push(pts[0]);
    Some(Polygon::new(LineString::from(pts), Vec::new()))
}

fn main_axis(p: &Polygon<f64>) -> Option<f64> {
    let r = p.minimum_rotated_rect()?;
    let c = &r.exterior().0;
    if c.len() < 3 {
        return None;
    }
    let (e1, e2) = (c[1] - c[0], c[2] - c[1]);
    let e = if e1.x.hypot(e1.y) >= e2.x.hypot(e2.y) { e1 } else { e2 };
    Some(e.y.atan2(e.x))
}

fn snap(p: &Polygon<f64>, s: &Settings) -> MultiPolygon<f64> {
    let keep = || MultiPolygon::new(vec![p.clone()]);
    let pa = p.unsigned_area();
    if pa < s.min_area {
        return keep();
    }
    let Some(axis) = main_axis(p) else { return keep() };
    let ext = &p.exterior().0;
    let open: Vec<[f64; 2]> = ext[..ext.len() - 1].iter().map(|c| [c.x, c.y]).collect();
    let Some(ring) = snap_ring(&open, axis, s, 1.5) else { return keep() };
    let mut pts: Vec<Coord<f64>> = ring.iter().map(|c| Coord { x: c[0], y: c[1] }).collect();
    pts.push(pts[0]);
    let mut q = Polygon::new(LineString::from(pts), Vec::new());
    if !q.is_valid() {
        match make_valid(&MultiPolygon::new(vec![q])).0.into_iter().max_by(|a, b| a.unsigned_area().total_cmp(&b.unsigned_area())) {
            Some(g) => q = Polygon::new(g.exterior().clone(), Vec::new()),
            None => return keep(),
        }
    }
    let q = q.simplify(0.05); // drop exactly collinear points
    let qa = q.unsigned_area();
    let pm = keep();
    let qm = MultiPolygon::new(vec![q]);
    if qa == 0.0 || (qa - pa).abs() > 0.15 * pa || qm.xor(&pm).unsigned_area() > 0.3 * pa {
        return pm;
    }
    if p.interiors().is_empty() {
        return qm;
    }
    let holes = MultiPolygon::new(p.interiors().iter().map(|h| Polygon::new(h.clone(), Vec::new())).collect());
    qm.difference(&holes)
}

#[derive(Clone, Copy, Debug)]
enum Line {
    H(f64),
    V(f64),
    F([f64; 2], [f64; 2]),
}

/// An open ring (n, 2) with its near-axis edges made axis-parallel (H, V), the rest left free (F); None if it can't be done.
fn snap_ring(c: &[[f64; 2]], axis: f64, s: &Settings, jog: f64) -> Option<Vec<[f64; 2]>> {
    let (ca, sa) = ((-axis).cos(), (-axis).sin());
    let p: Vec<[f64; 2]> = c.iter().map(|v| [ca * v[0] - sa * v[1], sa * v[0] + ca * v[1]]).collect();
    let n = p.len();
    if n < 4 {
        return None;
    }
    let mut length = vec![0f64; n];
    let mut kind = vec![0u8; n]; // 0 H, 1 V, 2 free
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        length[i] = dx.hypot(dy);
        let theta = dy.atan2(dx).to_degrees().rem_euclid(180.0);
        kind[i] = if theta < s.snap_deg || theta > 180.0 - s.snap_deg { 0 } else if (theta - 90.0).abs() < s.snap_deg { 1 } else { 2 };
    }
    let starts: Vec<usize> = (0..n).filter(|&i| kind[i] != kind[(i + n - 1) % n] || kind[i] == 2).collect();
    let &first = starts.first()?;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cur = vec![first];
    for j in 1..n {
        let i = (first + j) % n;
        if kind[i] == kind[*cur.last().unwrap()] && kind[i] != 2 {
            cur.push(i);
        } else {
            groups.push(std::mem::replace(&mut cur, vec![i]));
        }
    }
    groups.push(cur);
    let mut lines = Vec::with_capacity(groups.len());
    for g in &groups {
        let wsum: f64 = g.iter().map(|&i| length[i] + 1e-9).sum();
        let mean = |axis: usize| g.iter().map(|&i| (length[i] + 1e-9) * (p[i][axis] + p[(i + 1) % n][axis]) / 2.0).sum::<f64>() / wsum;
        lines.push(match kind[g[0]] {
            0 => Line::H(mean(1)),
            1 => Line::V(mean(0)),
            _ => Line::F(p[g[0]], p[(g[g.len() - 1] + 1) % n]),
        });
    }
    let mut origin: Vec<[f64; 2]> = groups.iter().map(|g| p[g[0]]).collect();
    if s.chamfer > 0.0 {
        drop_chamfers(&mut lines, &mut origin, s.chamfer, jog);
    }
    let m = lines.len();
    if m < 3 {
        return None;
    }
    let mut out = Vec::with_capacity(m);
    for j in 0..m {
        let (l1, l2) = (lines[(j + m - 1) % m], lines[j]);
        let o = origin[j];
        let q = match intersect(l1, l2) {
            Some(q) if (q[0] - o[0]).hypot(q[1] - o[1]) <= s.max_move => q,
            _ => {
                let mut q = o; // keep the point, on the snapped line(s) where it has one
                for line in [l1, l2] {
                    match line {
                        Line::H(v) => q[1] = v,
                        Line::V(v) => q[0] = v,
                        Line::F(..) => {}
                    }
                }
                q
            }
        };
        out.push(q);
    }
    Some(out.into_iter().map(|v| [v[0] * ca + v[1] * sa, -v[0] * sa + v[1] * ca]).collect())
}

/// Drop short runs of free edges between an H and a V line (the corner becomes square), and short runs between two parallel lines
/// less than `jog` apart (merged).
fn drop_chamfers(lines: &mut Vec<Line>, origin: &mut Vec<[f64; 2]>, chamfer: f64, jog: f64) {
    let free_length = |l: &Line| match l {
        Line::F(a, b) => (b[0] - a[0]).hypot(b[1] - a[1]),
        _ => 0.0,
    };
    let is_free = |l: &Line| matches!(l, Line::F(..));
    let mut changed = true;
    while changed && lines.len() > 4 {
        changed = false;
        let m = lines.len();
        for j in 0..m {
            if is_free(&lines[j]) || !is_free(&lines[(j + 1) % m]) {
                continue;
            }
            let mut run = Vec::new();
            let mut k = (j + 1) % m;
            while is_free(&lines[k]) && run.len() < m {
                run.push(k);
                k = (k + 1) % m;
            }
            if k == j && run.len() >= m - 1 {
                break;
            }
            if run.iter().map(|&r| free_length(&lines[r])).sum::<f64>() >= chamfer {
                continue;
            }
            let (drop, replace) = match (lines[j], lines[k]) {
                (Line::H(a), Line::H(b)) | (Line::V(a), Line::V(b)) if (a - b).abs() < jog => {
                    let mut d = run.clone();
                    d.push(k);
                    let mid = (a + b) / 2.0;
                    (d, Some(if matches!(lines[j], Line::H(_)) { Line::H(mid) } else { Line::V(mid) }))
                }
                (Line::H(_), Line::V(_)) | (Line::V(_), Line::H(_)) => (run.clone(), None),
                _ => continue,
            };
            if m - drop.len() < 4 {
                continue;
            }
            if let Some(r) = replace {
                lines[j] = r;
            }
            let keep: Vec<usize> = (0..m).filter(|t| !drop.contains(t)).collect();
            *lines = keep.iter().map(|&t| lines[t]).collect();
            *origin = keep.iter().map(|&t| origin[t]).collect();
            changed = true;
            break;
        }
    }
}

fn intersect(l1: Line, l2: Line) -> Option<[f64; 2]> {
    let pd = |l: Line| match l {
        Line::H(v) => ([0.0, v], [1.0, 0.0]),
        Line::V(v) => ([v, 0.0], [0.0, 1.0]),
        Line::F(a, b) => (a, [b[0] - a[0], b[1] - a[1]]),
    };
    let ((p1, d1), (p2, d2)) = (pd(l1), pd(l2));
    let den = d1[0] * d2[1] - d1[1] * d2[0];
    let (n1, n2) = (d1[0].hypot(d1[1]), d2[0].hypot(d2[1]));
    if n1 == 0.0 || n2 == 0.0 || den.abs() / (n1 * n2) < 20f64.to_radians().sin() {
        return None;
    }
    let t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den;
    Some([p1[0] + t * d1[0], p1[1] + t * d1[1]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(labels: &mut [i32], w: usize, id: i32, r0: usize, r1: usize, c0: usize, c1: usize) {
        for r in r0..r1 {
            for c in c0..c1 {
                labels[r * w + c] = id;
            }
        }
    }

    #[test]
    fn a_box_stays_a_box_and_a_disc_becomes_round() {
        let (h, w) = (128, 128);
        let mut labels = vec![0i32; h * w];
        rect(&mut labels, w, 1, 10, 40, 10, 60);
        for r in 0..h {
            for c in 0..w {
                if ((r as f64 - 90.0).powi(2) + (c as f64 - 90.0).powi(2)).sqrt() < 15.0 {
                    labels[r * w + c] = 2;
                }
            }
        }
        let out = outlines(&labels, h, w, &Settings::default());
        assert_eq!(out.len(), 2);
        let (_, b) = out.iter().find(|(k, _)| *k == 1).unwrap();
        assert_eq!(b.0.len(), 1);
        assert!(b.0[0].exterior().0.len() <= 6, "{:?}", b.0[0].exterior());
        assert!((b.unsigned_area() - 1500.0).abs() < 60.0, "{}", b.unsigned_area());
        let (_, d) = out.iter().find(|(k, _)| *k == 2).unwrap();
        assert_eq!(d.0[0].exterior().0.len(), 17);
        assert!((d.unsigned_area() - PI * 225.0).abs() < 60.0, "{}", d.unsigned_area());
    }

    #[test]
    fn touching_buildings_do_not_overlap() {
        let (h, w) = (96, 96);
        let mut labels = vec![0i32; h * w];
        rect(&mut labels, w, 1, 10, 50, 10, 40);
        rect(&mut labels, w, 2, 12, 48, 40, 80);
        let out = outlines(&labels, h, w, &Settings::default());
        assert_eq!(out.len(), 2);
        assert!(out[0].1.intersection(&out[1].1).unsigned_area() < 1e-6);
    }
}
