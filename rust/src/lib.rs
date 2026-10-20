//! Building-footprint postprocessing after the model: model maps -> instance ids -> regular outlines -> lon/lat polygons.
//! Used by the prediction pipeline (`python` feature, PyO3: the `hotpost` Python module) and the browser (`wasm` feature).
pub mod instances;
pub mod polygons;
pub mod regular;
pub mod vectorise;

#[cfg(feature = "python")]
mod python;
#[cfg(feature = "wasm")]
mod wasm;

/// The interior probability, the score the polygons get, of uint8 maps [4, h, w]
pub fn interior(maps: &[u8], n: usize) -> Vec<f32> {
    maps[..n].iter().map(|&v| v as f32 / 255.0).collect()
}
