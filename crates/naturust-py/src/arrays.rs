//! Conversion of array-like arguments with `numpy.asarray(x, dtype=float64)`, copied out of NumPy.

use naturust::{Point, Points};
use numpy::prelude::*;
use numpy::{PyArray1, PyArrayDyn, PyUntypedArray};
use pyo3::exceptions::{PyImportError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyMapping};

use crate::to_f64;

/// A float argument converted like `float(x)`, with an overflow as a `ValueError`.
pub struct Float(pub f64);

impl<'a, 'py> FromPyObject<'a, 'py> for Float {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        to_f64(&obj.to_owned())
            .map(Float)
            .map_err(|e| overflow_as_value_error(obj.py(), e))
    }
}

/// `float(10**400)` is a value error at the batch APIs, not an `OverflowError`.
pub fn overflow_as_value_error(py: Python<'_>, e: PyErr) -> PyErr {
    if !e.is_instance_of::<PyOverflowError>(py) {
        return e;
    }
    let err = PyValueError::new_err(e.value(py).to_string());
    err.set_cause(py, Some(e));
    err
}

/// Imports NumPy before the numpy crate touches its C API, which panics when NumPy is missing.
fn numpy(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("numpy").map_err(|e| {
        let err =
            PyImportError::new_err("run() and VertexMap need NumPy: pip install 'naturust[numpy]'");
        err.set_cause(py, Some(e));
        err
    })
}

fn call_numpy<'py>(
    x: &Bound<'py, PyAny>,
    function: &str,
    option: (&str, impl IntoPyObject<'py>),
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let py = x.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float64")?;
    kwargs.set_item(option.0, option.1)?;
    let array = numpy(py)?
        .call_method(function, (x,), Some(&kwargs))
        .map_err(|e| overflow_as_value_error(py, e))?;
    Ok(array.cast_into()?)
}

/// The values of `x` in C order, if `numpy.asarray(x, dtype=float64)` has a shape that `fits`.
/// The shape is checked before anything is copied.
fn shaped(
    x: &Bound<'_, PyAny>,
    name: &str,
    expected: &str,
    fits: impl Fn(&[usize]) -> bool,
) -> PyResult<Vec<f64>> {
    let check = |shape: &[usize]| {
        if fits(shape) {
            return Ok(());
        }
        let shape: Vec<String> = shape.iter().map(usize::to_string).collect();
        Err(PyValueError::new_err(format!(
            "{name} must have shape {expected}: got ({})",
            shape.join(", ")
        )))
    };
    numpy(x.py())?;
    // An array of another dtype is checked before asarray converts, and so copies, all of it.
    if let Ok(array) = x.cast::<PyUntypedArray>() {
        check(array.shape())?;
    }
    let array = call_numpy(x, "asarray", ("order", "K"))?;
    check(array.shape())?;
    // A strided or unaligned view, such as a field of a packed record array, is copied first.
    let requirements = PyList::new(x.py(), ["C", "A"])?;
    let array = call_numpy(array.as_any(), "require", ("requirements", requirements))?;
    let values = array.readonly().as_slice()?.to_vec();
    Ok(values)
}

/// An `(N, C)` array, or a length-0 sequence as 0 rows.
pub fn rows<const C: usize>(x: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; C]>> {
    let fits = |s: &[usize]| matches!(s, [_, c] if *c == C) || s == [0];
    let values = shaped(x, name, &format!("(N, {C})"), fits)?;
    Ok(values
        .chunks_exact(C)
        .map(|row| std::array::from_fn(|k| row[k]))
        .collect())
}

/// An `(len,)` array.
pub fn vector(x: &Bound<'_, PyAny>, name: &str, len: usize) -> PyResult<Vec<f64>> {
    shaped(x, name, &format!("({len},)"), |s| s == [len])
}

/// A `(3,)` array.
pub fn xyz(x: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    let values = shaped(x, name, "(3,)", |s| s == [3])?;
    Ok(std::array::from_fn(|k| values[k]))
}

/// A `(3, 3)` array.
pub fn matrix(x: &Bound<'_, PyAny>, name: &str) -> PyResult<[[f64; 3]; 3]> {
    let values = shaped(x, name, "(3, 3)", |s| s == [3, 3])?;
    Ok(std::array::from_fn(|r| {
        std::array::from_fn(|c| values[3 * r + c])
    }))
}

/// `{point: (x, y, z)}` with every one of the 19 points, extra names ignored, or a `(19, 3)` array.
pub fn points(x: &Bound<'_, PyAny>, name: &str) -> PyResult<Points> {
    let values = match x.cast::<PyMapping>() {
        Ok(mapping) => {
            let rows = PyList::empty(x.py());
            for point in Point::ALL {
                // Checked first: get_item on a defaultdict would insert the point.
                if !mapping.contains(point.name())? {
                    return Err(PyValueError::new_err(format!(
                        "{name} has no point {:?}",
                        point.name()
                    )));
                }
                rows.append(mapping.get_item(point.name())?)?;
            }
            shaped(rows.as_any(), name, "(19, 3)", |s| s == [19, 3])?
        }
        Err(_) => shaped(x, name, "(19, 3)", |s| s == [19, 3])?,
    };
    Ok(Points::from(std::array::from_fn(|i| {
        std::array::from_fn(|a| values[3 * i + a])
    })))
}

/// A new array of `values`, read in C order into `shape`.
pub fn new_array<'py, const D: usize>(
    py: Python<'py>,
    values: Vec<f64>,
    shape: [usize; D],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    PyArray1::from_vec(py, values).reshape(&shape[..])
}
