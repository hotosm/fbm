//! Port of src/inference/postprocess_vector.py `instance_map` (numpy + OpenCV), bit-exact.
//!
//! Input: the uint8 model maps [4, h, w] (interior, perimeter, vx, vy; value / 255, vectors as (v + 1) / 2).
//! Output: instance ids [h, w] (0 = background, 1..N), identical to the Python including the id order.

use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub footprint_interior: f32,
    pub footprint_border: f32,
    pub flow_steps: u32,
    pub flow_min_px: f32,
    pub min_instance_area: u32,
}

impl Default for Settings {
    // outputs/browser_poc/data/settings.json
    fn default() -> Self {
        Settings { footprint_interior: 0.73, footprint_border: 0.05, flow_steps: 155, flow_min_px: 12.0, min_instance_area: 25 }
    }
}

/// numpy: `maps.astype(np.float32) / 255` (float32 division, correctly rounded, as here)
#[inline]
fn prob(v: u8) -> f32 {
    v as f32 / 255.0f32
}

/// The unit step (dx / norm, dy / norm) for each (vx, vy) uint8 pair, as numpy computes it in float32:
/// d = v * 2 - 1; norm = max(hypot(dx, dy), 1e-6); dx / norm. hypot is computed in f64 and rounded once to f32, which is
/// the correctly rounded float32 hypot (checked against numpy on all 65536 pairs by scripts/check_tables.py).
pub fn step_table() -> Vec<[f32; 2]> {
    let mut t = vec![[0f32; 2]; 65536];
    for a in 0..256usize {
        for b in 0..256usize {
            let dx = prob(a as u8) * 2.0f32 - 1.0f32;
            let dy = prob(b as u8) * 2.0f32 - 1.0f32;
            let h = ((dx as f64) * (dx as f64) + (dy as f64) * (dy as f64)).sqrt() as f32;
            let norm = h.max(1e-6f32);
            t[a << 8 | b] = [dx / norm, dy / norm];
        }
    }
    t
}

/// `((1.0 - clip(interior, 0, 1)) * 255).astype(np.uint8)` in float32
#[inline]
fn ws_gray(v: u8) -> u8 {
    ((1.0f32 - prob(v).clamp(0.0, 1.0)) * 255.0f32) as u8
}

pub struct Scratch {
    table: Vec<[f32; 2]>,
}

impl Scratch {
    pub fn new() -> Self {
        Scratch { table: step_table() }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

pub fn instance_map(maps: &[u8], h: usize, w: usize, s: &Settings, scratch: &Scratch) -> Vec<i32> {
    let n = h * w;
    assert_eq!(maps.len(), 4 * n);
    let (interior, boundary, vxm, vym) = (&maps[0..n], &maps[n..2 * n], &maps[2 * n..3 * n], &maps[3 * n..4 * n]);
    let mut out = vec![0i32; n];

    // footprint = interior > t; footprint |= (boundary > b) & dilate(footprint, 3x3, iterations=2)  (= a 5x5 square)
    let core: Vec<bool> = interior.iter().map(|&v| prob(v) > s.footprint_interior).collect();
    let near = dilate_square(&core, h, w, 2);
    let footprint: Vec<bool> = (0..n).map(|i| core[i] || (prob(boundary[i]) > s.footprint_border && near[i])).collect();
    let pix: Vec<u32> = (0..n as u32).filter(|&i| footprint[i as usize]).collect(); // np.nonzero order
    if pix.is_empty() {
        return out;
    }

    // follow the vectors: per pixel, flow_steps steps of the unit vector at the pixel the position rounds to
    let table = &scratch.table;
    let step: Vec<[f32; 2]> = (0..n).map(|i| table[(vxm[i] as usize) << 8 | vym[i] as usize]).collect();
    let (hm, wm) = ((h - 1) as f32, (w - 1) as f32);
    let at = |y: f32, x: f32| -> usize {
        // np.clip(np.rint(v), 0, h - 1).astype(np.intp): rint is round half to even
        let iy = y.round_ties_even().clamp(0.0, hm) as i32 as usize;
        let ix = x.round_ties_even().clamp(0.0, wm) as i32 as usize;
        iy * w + ix
    };
    let mut end = vec![0u32; pix.len()];
    // LANES independent paths in lockstep: the steps of one path are a dependent chain of loads, interleaving hides the latency
    const LANES: usize = 16;
    for (chunk, ends) in pix.chunks(LANES).zip(end.chunks_mut(LANES)) {
        let m = chunk.len();
        let mut py = [0f32; LANES];
        let mut px = [0f32; LANES];
        for l in 0..m {
            py[l] = (chunk[l] as usize / w) as f32;
            px[l] = (chunk[l] as usize % w) as f32;
        }
        for _ in 0..s.flow_steps {
            for l in 0..LANES {
                let [dx, dy] = step[at(py[l], px[l])];
                px[l] += dx;
                py[l] += dy;
            }
        }
        for l in 0..m {
            ends[l] = at(py[l], px[l]) as u32;
        }
    }

    // np.add.at end counts of the paths that end inside the footprint; 5x5 unnormalised boxFilter (BORDER_REFLECT_101)
    let mut ends = vec![0u32; n];
    for &e in &end {
        if footprint[e as usize] {
            ends[e as usize] += 1;
        }
    }
    let density = box5_reflect101(&ends, h, w);
    let seeds: Vec<bool> = density.iter().map(|&d| d as f32 >= s.flow_min_px).collect();
    let (ncomp, centres) = connected_components8(&seeds, h, w);
    if ncomp == 0 {
        return out;
    }

    // markers: 1 background, 0 unknown, 2.. a centre
    let mut markers = vec![1i32; n];
    for (k, &p) in pix.iter().enumerate() {
        let e = end[k] as usize;
        markers[p as usize] = if footprint[e] { centres[e] + 1 } else { 0 };
    }
    for i in 0..n {
        if markers[i] == 1 && footprint[i] {
            markers[i] = 0;
        }
    }
    let gray: Vec<u8> = interior.iter().map(|&v| ws_gray(v)).collect();
    watershed(&gray, &mut markers, h, w);
    // -1 pixels take the max of their 3x3 cross (cv2.dilate on the float markers; the border does not count)
    let mut filled = markers.clone();
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if markers[i] == -1 {
                let mut m = -1;
                if y > 0 { m = m.max(markers[i - w]); }
                if y + 1 < h { m = m.max(markers[i + w]); }
                if x > 0 { m = m.max(markers[i - 1]); }
                if x + 1 < w { m = m.max(markers[i + 1]); }
                filled[i] = m;
            }
        }
    }
    let mut maxid = 0usize;
    for i in 0..n {
        let v = if filled[i] >= 2 && footprint[i] { filled[i] - 1 } else { 0 };
        out[i] = v;
        maxid = maxid.max(v as usize);
    }
    // keep instances >= min_instance_area px, renumbered 1.. in id order
    let mut counts = vec![0u32; maxid + 1];
    for &v in &out {
        counts[v as usize] += 1;
    }
    let mut renumber = vec![0i32; maxid + 1];
    let mut next = 1;
    for id in 1..=maxid {
        if counts[id] > 0 && counts[id] >= s.min_instance_area {
            renumber[id] = next;
            next += 1;
        }
    }
    for v in out.iter_mut() {
        *v = renumber[*v as usize];
    }
    out
}

/// binary dilation by a (2r+1) square, pixels outside the image do not count (cv2.dilate's default border)
fn dilate_square(m: &[bool], h: usize, w: usize, r: usize) -> Vec<bool> {
    let mut rows = vec![false; h * w];
    for y in 0..h {
        for x in 0..w {
            let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
            rows[y * w + x] = m[y * w + a..=y * w + b].iter().any(|&v| v);
        }
    }
    let mut out = vec![false; h * w];
    for y in 0..h {
        let (a, b) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            out[y * w + x] = (a..=b).any(|yy| rows[yy * w + x]);
        }
    }
    out
}

#[inline]
fn reflect101(i: isize, n: isize) -> usize {
    let mut i = i;
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * n - 2 - i };
    }
    i as usize
}

/// cv2.boxFilter(ends, -1, (5, 5), normalize=False) with BORDER_REFLECT_101. Integer counts, so exact like OpenCV's float sum.
fn box5_reflect101(v: &[u32], h: usize, w: usize) -> Vec<u32> {
    let (hi, wi) = (h as isize, w as isize);
    let mut rows = vec![0u32; h * w];
    for y in 0..h {
        for x in 0..wi {
            let mut s = 0;
            for d in -2..=2 {
                s += v[y * w + reflect101(x + d, wi)];
            }
            rows[y * w + x as usize] = s;
        }
    }
    let mut out = vec![0u32; h * w];
    for y in 0..hi {
        for x in 0..w {
            let mut s = 0;
            for d in -2..=2 {
                s += rows[reflect101(y + d, hi) * w + x];
            }
            out[y as usize * w + x] = s;
        }
    }
    out
}

/// cv2.connectedComponents (connectivity 8, CCL_DEFAULT = Spaghetti/BBDT on 2x2 blocks): component k (1..) is the k-th in the
/// order of the first 2x2 block (block-row-major) that holds one of its pixels. Returns (number of components, labels).
pub fn connected_components8(m: &[bool], h: usize, w: usize) -> (i32, Vec<i32>) {
    let mut lab = vec![0i32; h * w];
    let mut next = 0;
    let mut stack: Vec<usize> = Vec::new();
    for by in (0..h).step_by(2) {
        for bx in (0..w).step_by(2) {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (y, x) = (by + dy, bx + dx);
                if y >= h || x >= w {
                    continue;
                }
                let i = y * w + x;
                if !m[i] || lab[i] != 0 {
                    continue;
                }
                next += 1;
                lab[i] = next;
                stack.push(i);
                while let Some(p) = stack.pop() {
                    let (py, px) = ((p / w) as isize, (p % w) as isize);
                    for ny in py - 1..=py + 1 {
                        for nx in px - 1..=px + 1 {
                            if ny < 0 || nx < 0 || ny >= h as isize || nx >= w as isize {
                                continue;
                            }
                            let q = ny as usize * w + nx as usize;
                            if m[q] && lab[q] == 0 {
                                lab[q] = next;
                                stack.push(q);
                            }
                        }
                    }
                }
            }
        }
    }
    (next, lab)
}

/// cv2.watershed (modules/imgproc/src/segmentation.cpp) on a gray image (as BGR with equal channels): Meyer flooding with 256
/// FIFO queues keyed by the absolute gray difference to the neighbour the pixel was reached from, 4-neighbourhood, -1 where
/// two labels meet and on the image border.
pub fn watershed(img: &[u8], mask: &mut [i32], h: usize, w: usize) {
    const IN_QUEUE: i32 = -2;
    const WSHED: i32 = -1;
    let mut q: Vec<VecDeque<u32>> = (0..256).map(|_| VecDeque::new()).collect();
    let diff = |a: usize, b: usize| (img[a] as i32 - img[b] as i32).unsigned_abs() as usize;
    for x in 0..w {
        mask[x] = WSHED;
        mask[x + w * (h - 1)] = WSHED;
    }
    for y in 1..h - 1 {
        mask[y * w] = WSHED;
        mask[y * w + w - 1] = WSHED;
        for x in 1..w - 1 {
            let i = y * w + x;
            if mask[i] < 0 {
                mask[i] = 0;
            }
            if mask[i] == 0 && (mask[i - 1] > 0 || mask[i + 1] > 0 || mask[i - w] > 0 || mask[i + w] > 0) {
                let mut idx = 256;
                if mask[i - 1] > 0 { idx = idx.min(diff(i, i - 1)); }
                if mask[i + 1] > 0 { idx = idx.min(diff(i, i + 1)); }
                if mask[i - w] > 0 { idx = idx.min(diff(i, i - w)); }
                if mask[i + w] > 0 { idx = idx.min(diff(i, i + w)); }
                q[idx].push_back(i as u32);
                mask[i] = IN_QUEUE;
            }
        }
    }
    let mut active = match (0..256).find(|&k| !q[k].is_empty()) {
        Some(k) => k,
        None => return,
    };
    loop {
        if q[active].is_empty() {
            match (active + 1..256).find(|&k| !q[k].is_empty()) {
                Some(k) => active = k,
                None => break,
            }
        }
        let i = q[active].pop_front().unwrap() as usize;
        let mut lab = 0;
        for t in [mask[i - 1], mask[i + 1], mask[i - w], mask[i + w]] {
            if t > 0 {
                if lab == 0 {
                    lab = t;
                } else if t != lab {
                    lab = WSHED;
                }
            }
        }
        mask[i] = lab;
        if lab == WSHED {
            continue;
        }
        for j in [i - 1, i + 1, i - w, i + w] {
            if mask[j] == 0 {
                let t = diff(i, j);
                q[t].push_back(j as u32);
                active = active.min(t);
                mask[j] = IN_QUEUE;
            }
        }
    }
}
