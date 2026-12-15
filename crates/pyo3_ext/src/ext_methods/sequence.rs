use pyo3::{
    PyTypeCheck, intern,
    prelude::*,
    types::{DerefToPyAny, PyAny, PyInt, PyList, PyString, PyTuple},
};

use crate::types::PyDeque;
pub trait PySequenceExtMethods<'py> {
    fn count(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>>;
    fn index(
        &self,
        value: &Bound<'py, PyAny>,
        start: Option<&Bound<'py, PyAny>>,
        stop: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>>;
}
macro_rules! impl_sequence_ext_methods {
    ($($t:ty),*) => {
        $(
            impl<'py> PySequenceExtMethods<'py> for Bound<'py, $t> {
                fn count(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyInt>> {
                    count(self, value)
                }
                fn index(
                    &self,
                    value: &Bound<'py, PyAny>,
                    start: Option<&Bound<'py, PyAny>>,
                    stop: Option<&Bound<'py, PyAny>>,
                ) -> PyResult<Bound<'py, PyAny>> {
                    index(self, value, start, stop)
                }
            }
        )*
    };
}
impl_sequence_ext_methods!(PyList, PyTuple, PyDeque, PyString);

#[inline(always)]
pub(super) fn count<'py, T>(
    obj: &Bound<'py, T>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyInt>>
where
    T: PyTypeCheck + DerefToPyAny,
{
    obj.call_method1(intern!(obj.py(), "count"), (value,))
        .map(|x| unsafe { x.cast_into_unchecked::<PyInt>() })
}
#[inline(always)]
pub(super) fn index<'py, T>(
    obj: &Bound<'py, T>,
    value: &Bound<'py, PyAny>,
    start: Option<&Bound<'py, PyAny>>,
    stop: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>>
where
    T: PyTypeCheck + DerefToPyAny,
{
    let method_name = intern!(obj.py(), "index");
    match (start, stop) {
        (Some(start), Some(stop)) => obj.call_method1(method_name, (value, start, stop)),
        (Some(start), None) => obj.call_method1(method_name, (value, start)),
        (None, Some(stop)) => obj.call_method1(method_name, (value, stop)),
        (None, None) => obj.call_method1(method_name, (value,)),
    }
}
