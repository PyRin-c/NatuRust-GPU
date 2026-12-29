//! Conversion of array-like arguments with `numpy.asarray(x, dtype=float64)`, copied out of NumPy.

use naturust::{Point, Points};
use numpy::ndarray::ArrayViewD;
use numpy::prelude::*;
use numpy::{PyArray1, PyArrayDyn};
use pyo3::exceptions::{PyImportError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping};

use crate::to_f64;

/// Imports NumPy before the numpy crate touches its C API, which panics when NumPy is missing.
fn asarray<'py>(x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let py = x.py();
    let numpy = py.import("numpy").map_err(|e| {
        let err =
            PyImportError::new_err("run() and VertexMap need NumPy: pip install 'naturust[numpy]'");
        err.set_cause(py, Some(e));
        err
    })?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float64")?;
    Ok(numpy
        .call_method("asarray", (x,), Some(&kwargs))?
        .cast_into()?)
}

fn wrong_shape(name: &str, expected: &str, shape: &[usize]) -> PyErr {
    let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
    PyValueError::new_err(format!(
        "{name} must have shape {expected}: got ({})",
        shape.join(", ")
    ))
}

fn rows_of<const C: usize>(view: &ArrayViewD<'_, f64>) -> Vec<[f64; C]> {
    view.rows()
        .into_iter()
        .map(|row| std::array::from_fn(|k| row[k]))
        .collect()
}

/// An `(N, C)` array, or a length-0 sequence as 0 rows.
pub fn rows<const C: usize>(x: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; C]>> {
    let array = asarray(x)?;
    let array = array.readonly();
    let view = array.as_array();
    match view.shape() {
        [_, c] if *c == C => Ok(rows_of(&view)),
        [0] => Ok(Vec::new()),
        shape => Err(wrong_shape(name, &format!("(N, {C})"), shape)),
    }
}

/// An `(N,)` array.
pub fn vector(x: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let array = asarray(x)?;
    let array = array.readonly();
    let view = array.as_array();
    match view.shape() {
        [_] => Ok(view.iter().copied().collect()),
        shape => Err(wrong_shape(name, "(N,)", shape)),
    }
}

/// A `(3,)` array.
pub fn xyz(x: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    let values = vector(x, name)?;
    values
        .try_into()
        .map_err(|v: Vec<f64>| wrong_shape(name, "(3,)", &[v.len()]))
}

/// A `(3, 3)` array.
pub fn matrix(x: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 3]> {
    let array = asarray(x)?;
    let array = array.readonly();
    let view = array.as_array();
    match view.shape() {
        [3, 3] => Ok(std::array::from_fn(|r| {
            std::array::from_fn(|c| view[[r, c]])
        })),
        shape => Err(wrong_shape(name, "(3, 3)", shape)),
    }
}

/// `{point: (x, y, z)}` with every one of the 19 points, extra names ignored, or a `(19, 3)` array.
pub fn points(x: &Bound<'_, PyAny>, name: &str) -> PyResult<Points> {
    let Ok(mapping) = x.cast::<PyMapping>() else {
        let rows = rows::<3>(x, name)?;
        let values: [[f64; 3]; 19] = rows
            .try_into()
            .map_err(|r: Vec<_>| wrong_shape(name, "(19, 3)", &[r.len(), 3]))?;
        return Ok(Points::from(values));
    };
    let mut values = [[0.0; 3]; 19];
    for (point, slot) in Point::ALL.into_iter().zip(&mut values) {
        let value = mapping.get_item(point.name()).map_err(|_| {
            PyValueError::new_err(format!("{name} has no point {:?}", point.name()))
        })?;
        let mut count = 0;
        for v in value.try_iter()? {
            let v = to_f64(&v?)?;
            if let Some(s) = slot.get_mut(count) {
                *s = v;
            }
            count += 1;
        }
        if count != 3 {
            return Err(PyValueError::new_err(format!(
                "{name}[{:?}] must have 3 values: got {count}",
                point.name()
            )));
        }
    }
    Ok(Points::from(values))
}

/// A new array of `values`, read in C order into `shape`.
pub fn new_array<'py, const D: usize>(
    py: Python<'py>,
    values: Vec<f64>,
    shape: [usize; D],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    PyArray1::from_vec(py, values).reshape(&shape[..])
}
