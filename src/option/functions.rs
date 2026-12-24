use pyo3::{IntoPyObjectExt, prelude::*};
use tap::Pipe;

use crate::option::{PyNull, PySome};
#[pyfunction(name = "option")]
pub fn new_option(value: Bound<'_, PyAny>) -> Bound<'_, PyAny> {
    let py = value.py();
    if value.is_none() {
        PyNull::get(py).into_bound(py).into_any()
    } else {
        value
            .unbind()
            .pipe(PySome::new)
            .into_pyobject(py)
            .expect("Failed to convert PySome to a pyobject")
            .into_any()
    }
}

#[pyfunction]
pub fn then_if_some(value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let py = value.py();
    if value.is_truthy()? {
        value.to_owned().unbind().pipe(PySome::new).into_py_any(py)
    } else {
        PyNull::get_any_ok(py)
    }
}

#[pyfunction(signature = (value, *, predicate))]
pub fn then_if_true(value: &Bound<'_, PyAny>, predicate: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let py = value.py();
    if predicate.call1((value,))?.is_truthy()? {
        value.to_owned().unbind().pipe(PySome::new).into_py_any(py)
    } else {
        PyNull::get_any_ok(py)
    }
}
