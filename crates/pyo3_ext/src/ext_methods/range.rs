use pyo3::{
    prelude::*,
    types::{PyInt, PyRange},
};

use crate::ext_methods::sequence;
/// The `index` method is different on `range`, so we need to implement it separately.
pub trait PyRangeExtMethods<'py> {
    fn count(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>>;
    fn index(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>>;
}
impl<'py> PyRangeExtMethods<'py> for Bound<'py, PyRange> {
    fn count(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        sequence::count(self, value)
    }
    fn index(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
        sequence::index(self, value, None, None)
            .map(|x| unsafe { x.cast_into_unchecked::<PyInt>() })
    }
}
