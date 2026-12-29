use naturust::VertexMapOptions;
use numpy::PyArrayDyn;
use pyo3::exceptions::{PyIndexError, PyOverflowError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::arrays::{self, Float};
use crate::to_py_err;

/// Spreads the displacement of the 19 points over the vertices of a mesh.
///
/// This only joins the 19 points smoothly. It does not make the model more accurate, and it adds no
/// motion between the points. Build one per side with that side's model.rest and tip. When size is
/// not 1, divide the chest positions by size before passing them to drive_from_poses.
#[pyclass(module = "naturust", frozen)]
pub struct VertexMap {
    inner: naturust::VertexMap,
}

#[pymethods]
impl VertexMap {
    #[new]
    #[pyo3(
        signature = (vertices, tip, rest, *, size = Float(1.0), spread = Float(0.022), reach = Float(0.05)),
        text_signature = "(vertices, tip, rest, *, size=1.0, spread=0.022, reach=0.05)"
    )]
    fn new(
        vertices: &Bound<'_, PyAny>,
        tip: &Bound<'_, PyAny>,
        rest: &Bound<'_, PyAny>,
        size: Float,
        spread: Float,
        reach: Float,
    ) -> PyResult<Self> {
        let vertices = arrays::rows::<3>(vertices, "vertices")?;
        let tip = arrays::xyz(tip, "tip")?;
        let rest = arrays::points(rest, "rest")?;
        let options = VertexMapOptions {
            size: size.0,
            spread: spread.0,
            reach: reach.0,
        };
        naturust::VertexMap::new(&vertices, tip, &rest, options)
            .map(|inner| VertexMap { inner })
            .map_err(to_py_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// The nonzero weights of one vertex, {point: weight} in POINTS order.
    fn weights<'py>(
        &self,
        py: Python<'py>,
        vertex: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out_of_range = || {
            PyIndexError::new_err(format!(
                "vertex must be at least 0 and less than {}",
                self.inner.len()
            ))
        };
        let index = match vertex.extract::<usize>() {
            Ok(i) if i < self.inner.len() => i,
            Ok(_) => return Err(out_of_range()),
            Err(e) if e.is_instance_of::<PyOverflowError>(py) => return Err(out_of_range()),
            Err(e) => return Err(e),
        };
        let dict = PyDict::new(py);
        for (point, w) in self.inner.weights(index) {
            dict.set_item(point.name(), w)?;
        }
        Ok(dict)
    }

    /// The displacement in metres to add to each skinned vertex, shape (V, 3).
    ///
    /// displacement is a dict from step() or one (19, 3) frame from run(). With rotation, the chest
    /// rotation of the frame, the result is in world axes.
    #[pyo3(signature = (displacement, rotation = None))]
    fn apply<'py>(
        &self,
        py: Python<'py>,
        displacement: &Bound<'py, PyAny>,
        rotation: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let displacement = arrays::points(displacement, "displacement")?;
        let rotation = rotation
            .map(|r| arrays::matrix(r, "rotation"))
            .transpose()?;
        let mut out = vec![[0.0; 3]; self.inner.len()];
        py.detach(|| self.inner.apply(&displacement, rotation.as_ref(), &mut out))
            .map_err(to_py_err)?;
        let len = out.len();
        arrays::new_array(py, out.into_flattened(), [len, 3])
    }
}
