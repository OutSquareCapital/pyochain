use pyo3::prelude::*;

use crate::pylibs::registery::UPDATE_WRAPPER;

#[inline(always)]
pub fn update_wrapper<'py>(
    wrapper: &Bound<'py, PyAny>,
    wrapped: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    UPDATE_WRAPPER
        .import(wrapped.py())
        .call1((wrapper, wrapped))
}
