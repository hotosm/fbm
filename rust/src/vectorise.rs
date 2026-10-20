//! Label map -> the buildings of a tile in lon/lat, as src/predictions/geo.py `vectorise` did: one (multi)polygon per instance, its mean
//! score, whether it touches the tile border, as WKB or GeoJSON.

use geo::{Area, BoundingRect, Coord, LineString, MultiPolygon, Polygon, Simplify, Validation};

use crate::polygons::{per_component, trace};
use crate::regular::{self, make_valid};

pub struct Instance {
    pub id: i32,
    pub geometry: MultiPolygon<f64>, // lon/lat; one part is written as a Polygon
    pub score: f64,                  // mean of `score` inside the instance
    pub border: bool,                // touches the tile border
}

pub struct Vectorised {
    pub instances: Vec<Instance>,
    pub foreground_px: u64, // pixels of the label map that belong to an instance
    pub area_px: f64,       // area of the polygons, in the same pixels
}

/// Pixel (x right, y down) on a grid x grid tile (x, y) at zoom z -> lon/lat (web-mercator tile arithmetic, as pipeline.tile).
pub fn lonlat(px: f64, py: f64, x: i64, y: i64, z: u32, grid: usize) -> Coord<f64> {
    let n = (1u64 << z) as f64;
    let lon = (x as f64 + px / grid as f64) / n * 360.0 - 180.0;
    let lat = (std::f64::consts::PI * (1.0 - 2.0 * (y as f64 + py / grid as f64) / n)).sinh().atan().to_degrees();
    Coord { x: lon, y: lat }
}

/// One polygon (or multipolygon) per instance of `labels` [h, w] (0 = background), in lon/lat of tile (x, y) at zoom z, holes under
/// `min_hole_px` filled. With `regularise` the outlines are `regular::outlines`; without, the pixel outlines simplified by
/// `simplify_px` (Douglas-Peucker; 0 keeps the exact pixel edges).
#[allow(clippy::too_many_arguments)]
pub fn vectorise(labels: &[i32], score: &[f32], h: usize, w: usize, x: i64, y: i64, z: u32, simplify_px: f64, min_hole_px: f64, regularise: Option<&regular::Settings>) -> Vectorised {
    let n = labels.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut out = Vectorised { instances: Vec::new(), foreground_px: 0, area_px: 0.0 };
    if n == 0 {
        return out;
    }
    let mut counts = vec![0u64; n + 1];
    let mut sums = vec![0f64; n + 1];
    for (&k, &s) in labels.iter().zip(score) {
        if k > 0 {
            counts[k as usize] += 1;
            sums[k as usize] += s as f64;
        }
    }
    out.foreground_px = counts.iter().sum();
    let shapes: Vec<(i32, MultiPolygon<f64>)> = match regularise {
        // sub-pixel vertices that nearly touch would make the lon/lat polygon invalid: to a 1e-3 px grid, then repaired
        Some(s) => regular::outlines(labels, h, w, s).into_iter().map(|(k, g)| (k, make_valid(&round(&g, 1e3)))).collect(),
        None => pixel_outlines(labels, h, w, simplify_px),
    };
    for (id, g) in shapes {
        let parts: Vec<&Polygon<f64>> = g.0.iter().filter(|p| p.exterior().0.len() >= 4 && p.unsigned_area() > 0.0).collect();
        if parts.is_empty() {
            continue;
        }
        let Some(bb) = MultiPolygon::new(parts.iter().map(|p| (*p).clone()).collect()).bounding_rect() else { continue };
        out.area_px += parts.iter().map(|p| p.unsigned_area()).sum::<f64>();
        let to_lonlat = |r: &LineString<f64>| LineString::from(r.0.iter().map(|c| lonlat(c.x, c.y, x, y, z, w)).collect::<Vec<_>>());
        let mut geometry = MultiPolygon::new(
            parts
                .iter()
                .map(|p| {
                    let holes = p.interiors().iter().filter(|hl| Polygon::new((*hl).clone(), Vec::new()).unsigned_area() >= min_hole_px).map(to_lonlat).collect();
                    Polygon::new(to_lonlat(p.exterior()), holes)
                })
                .collect(),
        );
        if !geometry.is_valid() {
            geometry = make_valid(&geometry);
        }
        let k = id as usize;
        out.instances.push(Instance {
            id,
            geometry,
            score: sums[k] / counts[k].max(1) as f64,
            border: bb.min().x <= 0.0 || bb.min().y <= 0.0 || bb.max().x >= w as f64 || bb.max().y >= h as f64,
        });
    }
    out
}

fn round(g: &MultiPolygon<f64>, f: f64) -> MultiPolygon<f64> {
    use geo::MapCoords;
    g.map_coords(|c| Coord { x: (c.x * f).round() / f, y: (c.y * f).round() / f })
}

/// label id -> its pixel-edge polygons (rasterio.features.shapes), each simplified by `simplify_px` if that keeps it valid
fn pixel_outlines(labels: &[i32], h: usize, w: usize, simplify_px: f64) -> Vec<(i32, MultiPolygon<f64>)> {
    let t = trace(labels, h, w);
    let mut by_label: std::collections::BTreeMap<i32, Vec<Polygon<f64>>> = Default::default();
    for (c, p) in per_component(&t).into_iter().enumerate().skip(1) {
        if p.is_empty() || p[0].len() < 4 {
            continue;
        }
        let ring = |r: &Vec<[f64; 2]>| LineString::from(r.iter().map(|c| Coord { x: c[0], y: c[1] }).collect::<Vec<_>>());
        let poly = Polygon::new(ring(&p[0]), p[1..].iter().map(ring).collect());
        let poly = if simplify_px > 0.0 {
            let q = poly.simplify(simplify_px);
            if q.is_valid() && q.unsigned_area() > 0.0 { q } else { poly }
        } else {
            poly
        };
        by_label.entry(t.comp_label[c]).or_default().push(poly);
    }
    by_label.into_iter().map(|(k, ps)| (k, MultiPolygon::new(ps))).collect()
}

/// ISO WKB, little endian, 2D: a Polygon for one part, else a MultiPolygon
pub fn wkb(g: &MultiPolygon<f64>) -> Vec<u8> {
    fn polygon(b: &mut Vec<u8>, p: &Polygon<f64>) {
        b.push(1);
        b.extend(3u32.to_le_bytes());
        b.extend((1 + p.interiors().len() as u32).to_le_bytes());
        for r in std::iter::once(p.exterior()).chain(p.interiors()) {
            b.extend((r.0.len() as u32).to_le_bytes());
            for c in &r.0 {
                b.extend(c.x.to_le_bytes());
                b.extend(c.y.to_le_bytes());
            }
        }
    }
    let mut b = Vec::new();
    if let [p] = &g.0[..] {
        polygon(&mut b, p);
    } else {
        b.push(1);
        b.extend(6u32.to_le_bytes());
        b.extend((g.0.len() as u32).to_le_bytes());
        for p in &g.0 {
            polygon(&mut b, p);
        }
    }
    b
}

/// GeoJSON FeatureCollection, properties {id, score (3 decimals)}, a Polygon for one part, else a MultiPolygon
pub fn geojson(v: &Vectorised) -> String {
    use std::fmt::Write;
    let ring = |s: &mut String, r: &LineString<f64>| {
        s.push('[');
        for (i, c) in r.0.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            write!(s, "[{},{}]", c.x, c.y).unwrap();
        }
        s.push(']');
    };
    let polygon = |s: &mut String, p: &Polygon<f64>| {
        s.push('[');
        for (i, r) in std::iter::once(p.exterior()).chain(p.interiors()).enumerate() {
            if i > 0 {
                s.push(',');
            }
            ring(s, r);
        }
        s.push(']');
    };
    let mut s = String::from("{\"type\":\"FeatureCollection\",\"features\":[");
    for (i, f) in v.instances.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        write!(s, "{{\"type\":\"Feature\",\"properties\":{{\"id\":{},\"score\":{}}},\"geometry\":", f.id, (f.score * 1000.0).round() / 1000.0).unwrap();
        if let [p] = &f.geometry.0[..] {
            s.push_str("{\"type\":\"Polygon\",\"coordinates\":");
            polygon(&mut s, p);
        } else {
            s.push_str("{\"type\":\"MultiPolygon\",\"coordinates\":[");
            for (j, p) in f.geometry.0.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                polygon(&mut s, p);
            }
            s.push(']');
        }
        s.push_str("}}");
    }
    s.push_str("]}");
    s
}
