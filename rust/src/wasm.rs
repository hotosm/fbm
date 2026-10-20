use wasm_bindgen::prelude::*;

use crate::{instances, interior, polygons, regular, vectorise};

/// Keeps the step table (65536 entries) between chips.
#[wasm_bindgen]
pub struct Post {
    scratch: instances::Scratch,
    settings: instances::Settings,
}

#[wasm_bindgen]
impl Post {
    /// The instance settings (settings.json: FOOTPRINT_INTERIOR, FOOTPRINT_BORDER, FLOW_STEPS, FLOW_MIN_PX, MIN_INSTANCE_AREA).
    #[wasm_bindgen(constructor)]
    pub fn new(footprint_interior: f32, footprint_border: f32, flow_steps: u32, flow_min_px: u32, min_instance_area: u32) -> Post {
        Post {
            scratch: instances::Scratch::new(),
            settings: instances::Settings { footprint_interior, footprint_border, flow_steps, flow_min_px: flow_min_px as f32, min_instance_area },
        }
    }

    /// uint8 maps [4, h, w] (h = w = 512 for a chip) -> instance ids [h, w] as an Int32Array (0 = background), identical to
    /// postprocess_vector.instance_map.
    pub fn instances(&self, maps: &[u8], h: usize, w: usize) -> Vec<i32> {
        instances::instance_map(maps, h, w, &self.settings, &self.scratch)
    }

    /// instance ids -> GeoJSON-like FeatureCollection (pixel coordinates, MultiPolygon per id). tolerance 0: the exact
    /// pixel-edge polygons of rasterio.features.shapes; > 0: shared-edge aware Visvalingam-Whyatt (area < tolerance^2 dropped).
    pub fn polygons(&self, labels: &[i32], h: usize, w: usize, tolerance: f64) -> String {
        let t = polygons::trace(labels, h, w);
        let p = if tolerance > 0.0 { polygons::simplify_coverage(&t, tolerance) } else { polygons::polygons(&t) };
        polygons::to_geojson(&p)
    }

    /// uint8 maps [4, h, w] of tile (x, y) at zoom z -> the GeoJSON FeatureCollection in lon/lat the pipeline writes (properties id and
    /// score): regular outlines, or with `regularise` false the exact pixel-edge polygons.
    #[allow(clippy::too_many_arguments)]
    pub fn vectorise(&self, maps: &[u8], h: usize, w: usize, x: f64, y: f64, z: u32, regularise: bool) -> String {
        let labels = self.instances(maps, h, w);
        let s = regular::Settings::default();
        let v = vectorise::vectorise(&labels, &interior(maps, h * w), h, w, x as i64, y as i64, z, 0.0, 2.0, regularise.then_some(&s));
        vectorise::geojson(&v)
    }
}
