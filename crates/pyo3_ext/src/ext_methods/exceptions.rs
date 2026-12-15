use pyo3::{exceptions::PyKeyError, prelude::*};

pub trait KeyErrorExt {
    fn missing(key: &Bound<'_, PyAny>) -> PyErr;
}
impl KeyErrorExt for PyKeyError {
    #[inline]
    fn missing(key: &Bound<'_, PyAny>) -> PyErr {
        Self::new_err((key.clone().unbind(),))
    }
}
