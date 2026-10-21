//! The `hotpost` Python module: what src/predictions/geo.py calls in the worker processes.
use numpy::{PyArray2, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::vectorise as vec;
use crate::{instances, interior, regular};

type Found<'py> = (Vec<(i32, Bound<'py, PyBytes>, f64, bool)>, u64, f64);

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, key: &str, default: T) -> PyResult<T> {
    match d.get_item(key)? {
        Some(v) => v.extract().map_err(Into::into),
        None => Ok(default),
    }
}

/// instance settings from postprocess_vector.Settings as a dict (dataclasses.asdict)
fn flow_settings(d: &Bound<'_, PyDict>) -> PyResult<instances::Settings> {
    let s = instances::Settings::default();
    Ok(instances::Settings {
        footprint_interior: get(d, "footprint_interior", s.footprint_interior)?,
        footprint_border: get(d, "footprint_border", s.footprint_border)?,
        flow_steps: get(d, "flow_steps", s.flow_steps)?,
        flow_min_px: get(d, "flow_min_px", s.flow_min_px)?,
        min_instance_area: get(d, "min_instance_area", s.min_instance_area)?,
    })
}

/// regular.Settings from a dict with its field names (the defaults for the ones left out)
fn regular_settings(d: &Bound<'_, PyDict>) -> PyResult<regular::Settings> {
    let s = regular::Settings::default();
    Ok(regular::Settings {
        sigma: get(d, "sigma", s.sigma)?,
        up: get(d, "up", s.up)?,
        tolerance: get(d, "tolerance", s.tolerance)?,
        snap_deg: get(d, "snap_deg", s.snap_deg)?,
        chamfer: get(d, "chamfer", s.chamfer)?,
        corner: get(d, "corner", s.corner)?,
        max_move: get(d, "max_move", s.max_move)?,
        round_circ: get(d, "round_circ", s.round_circ)?,
        round_rect: get(d, "round_rect", s.round_rect)?,
        round_fit: get(d, "round_fit", s.round_fit)?,
        round_aspect: get(d, "round_aspect", s.round_aspect)?,
        round_n: get(d, "round_n", s.round_n)?,
        min_area: get(d, "min_area", s.min_area)?,
    })
}

fn found<'py>(py: Python<'py>, v: vec::Vectorised) -> Found<'py> {
    let rows = v.instances.iter().map(|i| (i.id, PyBytes::new(py, &vec::wkb(&i.geometry)), i.score, i.border)).collect();
    (rows, v.foreground_px, v.area_px)
}

fn square(shape: &[usize]) -> PyResult<(usize, usize)> {
    let (h, w) = (shape[shape.len() - 2], shape[shape.len() - 1]);
    if h != w {
        return Err(PyValueError::new_err(format!("the maps must be square, not {h} x {w}")));
    }
    Ok((h, w))
}

/// The default regular.Settings, as a dict.
#[pyfunction]
fn regular_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let s = regular::Settings::default();
    let d = PyDict::new(py);
    for (k, v) in [("sigma", s.sigma), ("tolerance", s.tolerance), ("snap_deg", s.snap_deg), ("chamfer", s.chamfer), ("corner", s.corner), ("max_move", s.max_move), ("round_circ", s.round_circ), ("round_rect", s.round_rect), ("round_fit", s.round_fit), ("round_aspect", s.round_aspect), ("min_area", s.min_area)] {
        d.set_item(k, v)?;
    }
    d.set_item("up", s.up)?;
    d.set_item("round_n", s.round_n)?;
    Ok(d)
}

/// uint8 maps [4, H, W] (interior, perimeter, vector x, vector y; value / 255) of tile (x, y) at zoom z -> (instances, foreground_px,
/// area_px), instances as (id, WKB in lon/lat, mean interior probability, touches the border). `flow`: postprocess_vector.Settings as a
/// dict; `regularise`: regular settings as a dict, or None for the pixel outlines simplified by `simplify_px`.
#[pyfunction]
#[pyo3(signature = (maps, x, y, z, flow, regularise, simplify_px=1.0, min_hole_px=2.0))]
#[allow(clippy::too_many_arguments)]
fn vectorise_maps<'py>(py: Python<'py>, maps: PyReadonlyArray3<'py, u8>, x: i64, y: i64, z: u32, flow: &Bound<'py, PyDict>, regularise: Option<&Bound<'py, PyDict>>, simplify_px: f64, min_hole_px: f64) -> PyResult<Found<'py>> {
    let (h, w) = square(maps.shape())?;
    if maps.shape()[0] != 4 {
        return Err(PyValueError::new_err("vectorise_maps takes the 4 maps of the vector watershed"));
    }
    let m = maps.as_slice()?;
    let flow = flow_settings(flow)?;
    let reg = regularise.map(regular_settings).transpose()?;
    let labels = instances::instance_map(m, h, w, &flow, &instances::Scratch::new());
    Ok(found(py, vec::vectorise(&labels, &interior(m, h * w), h, w, x, y, z, simplify_px, min_hole_px, reg.as_ref())))
}

/// `vectorise_maps` georeferenced by an affine `transform` (a, b, c, d, e, f) as GDAL/rasterio: world x = a*col + b*row + c, world y =
/// d*col + e*row + f, for (col, row) of the H x W map grid; the WKB is in the transform's CRS.
#[pyfunction]
#[pyo3(signature = (maps, transform, flow, regularise, simplify_px=1.0, min_hole_px=2.0))]
fn vectorise_maps_affine<'py>(py: Python<'py>, maps: PyReadonlyArray3<'py, u8>, transform: (f64, f64, f64, f64, f64, f64), flow: &Bound<'py, PyDict>, regularise: Option<&Bound<'py, PyDict>>, simplify_px: f64, min_hole_px: f64) -> PyResult<Found<'py>> {
    let (h, w) = square(maps.shape())?;
    if maps.shape()[0] != 4 {
        return Err(PyValueError::new_err("vectorise_maps_affine takes the 4 maps of the vector watershed"));
    }
    let (a, b, c, d, e, f) = transform;
    let m = maps.as_slice()?;
    let flow = flow_settings(flow)?;
    let reg = regularise.map(regular_settings).transpose()?;
    let labels = instances::instance_map(m, h, w, &flow, &instances::Scratch::new());
    Ok(found(py, vec::vectorise_to(&labels, &interior(m, h * w), h, w, vec::Georef::Affine([a, b, c, d, e, f]), simplify_px, min_hole_px, reg.as_ref())))
}

/// int32 instance ids [H, W] (0 = background) and float32 scores [H, W] of tile (x, y) at zoom z -> (instances, foreground_px, area_px)
/// as `vectorise_maps`, for the models whose instances are found in Python.
#[pyfunction]
#[pyo3(signature = (labels, score, x, y, z, regularise, simplify_px=1.0, min_hole_px=2.0))]
#[allow(clippy::too_many_arguments)]
fn vectorise<'py>(py: Python<'py>, labels: PyReadonlyArray2<'py, i32>, score: PyReadonlyArray2<'py, f32>, x: i64, y: i64, z: u32, regularise: Option<&Bound<'py, PyDict>>, simplify_px: f64, min_hole_px: f64) -> PyResult<Found<'py>> {
    let (h, w) = square(labels.shape())?;
    let reg = regularise.map(regular_settings).transpose()?;
    Ok(found(py, vec::vectorise(labels.as_slice()?, score.as_slice()?, h, w, x, y, z, simplify_px, min_hole_px, reg.as_ref())))
}

/// uint8 maps [4, H, W] -> int32 instance ids [H, W], identical to postprocess_vector.instance_map.
#[pyfunction]
fn instance_map<'py>(py: Python<'py>, maps: PyReadonlyArray3<'py, u8>, flow: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let (h, w) = square(maps.shape())?;
    let labels = instances::instance_map(maps.as_slice()?, h, w, &flow_settings(flow)?, &instances::Scratch::new());
    Ok(PyArray2::from_vec2(py, &labels.chunks(w).map(<[i32]>::to_vec).collect::<Vec<_>>())?)
}

/// int32 instance ids [H, W] -> [(id, WKB of its regular outline in pixel coordinates)], for comparing with predictions/regular.py.
#[pyfunction]
#[pyo3(signature = (labels, regularise=None))]
fn outlines<'py>(py: Python<'py>, labels: PyReadonlyArray2<'py, i32>, regularise: Option<&Bound<'py, PyDict>>) -> PyResult<Vec<(i32, Bound<'py, PyBytes>)>> {
    let (h, w) = square(labels.shape())?;
    let s = regularise.map(regular_settings).transpose()?.unwrap_or_default();
    Ok(regular::outlines(labels.as_slice()?, h, w, &s).iter().map(|(k, g)| (*k, PyBytes::new(py, &vec::wkb(g)))).collect())
}

#[pymodule]
fn hotpost(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vectorise_maps, m)?)?;
    m.add_function(wrap_pyfunction!(vectorise_maps_affine, m)?)?;
    m.add_function(wrap_pyfunction!(vectorise, m)?)?;
    m.add_function(wrap_pyfunction!(instance_map, m)?)?;
    m.add_function(wrap_pyfunction!(outlines, m)?)?;
    m.add_function(wrap_pyfunction!(regular_defaults, m)?)?;
    Ok(())
}
