//! Native run over a .npy of maps [N, 4, H, W] uint8 (read with a memory-light seek per chip).
//!   bench MAPS.npy TOL stream [N]   per chip to stdout: u32 LE json length, json {"i","instances_ms","polygons_ms","geojson"}, int32 labels
//!   bench MAPS.npy TOL time [N]     only the timings (median ms per chip) as JSON
//!   bench --table OUT.bin           the step table, for scripts/check_tables.py
use hotpost::{instances, polygons};
use std::io::{Read, Seek, SeekFrom, Write};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "--table" {
        let t = instances::step_table();
        let b: Vec<u8> = t.iter().flat_map(|p| p.iter().flat_map(|v| v.to_le_bytes())).collect();
        std::fs::write(&a[2], b).unwrap();
        return;
    }
    let mut f = std::fs::File::open(&a[1]).unwrap();
    let mut head = vec![0u8; 10];
    f.read_exact(&mut head).unwrap();
    let hl = u16::from_le_bytes([head[8], head[9]]) as usize;
    let mut hb = vec![0u8; hl];
    f.read_exact(&mut hb).unwrap();
    let header = String::from_utf8(hb).unwrap();
    let shape: Vec<usize> = header.split('(').nth(1).unwrap().split(')').next().unwrap().split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let (mut n, h, w) = (shape[0], shape[2], shape[3]);
    let tol: f64 = a[2].parse().unwrap();
    let stream = a[3] == "stream";
    if let Some(k) = a.get(4) { n = n.min(k.parse().unwrap()); }
    let s = instances::Settings::default();
    let scratch = instances::Scratch::new();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let (mut ti, mut tp) = (Vec::new(), Vec::new());
    let mut maps = vec![0u8; 4 * h * w];
    for i in 0..n {
        f.seek(SeekFrom::Start((10 + hl + i * 4 * h * w) as u64)).unwrap();
        f.read_exact(&mut maps).unwrap();
        let t0 = Instant::now();
        let lab = instances::instance_map(&maps, h, w, &s, &scratch);
        let t1 = Instant::now();
        let tr = polygons::trace(&lab, h, w);
        let p = if tol > 0.0 { polygons::simplify_coverage(&tr, tol) } else { polygons::polygons(&tr) };
        let g = polygons::to_geojson(&p);
        let t2 = Instant::now();
        let (a1, a2) = ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3);
        ti.push(a1);
        tp.push(a2);
        if stream {
            let js = format!("{{\"i\":{i},\"instances_ms\":{a1},\"polygons_ms\":{a2},\"geojson\":{g}}}");
            out.write_all(&(js.len() as u32).to_le_bytes()).unwrap();
            out.write_all(js.as_bytes()).unwrap();
            out.write_all(&lab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }
    if !stream {
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        writeln!(out, "{{\"chips\":{n},\"instances_ms_median\":{:.2},\"polygons_ms_median\":{:.2}}}", med(&mut ti), med(&mut tp)).unwrap();
    }
}
