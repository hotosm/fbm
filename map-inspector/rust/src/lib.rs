//! Building-footprint postprocessing for the browser: model maps -> instance ids -> polygons (pixel coordinates).
pub mod instances;
pub mod polygons;

use wasm_bindgen::prelude::*;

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
}
