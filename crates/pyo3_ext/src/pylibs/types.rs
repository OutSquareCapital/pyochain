use pyo3::prelude::*;

use crate::pylibs::registery::METHOD_TYPE;

#[inline(always)]
pub fn bind_method<'py>(
    func: &Bound<'py, PyAny>,
    instance: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    METHOD_TYPE.import(instance.py()).call1((func, instance))
}
