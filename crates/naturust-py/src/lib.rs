use pyo3::prelude::*;

#[pymodule]
fn _naturust(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
