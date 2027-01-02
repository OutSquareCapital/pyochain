use crate::{
    abc::{self},
    builtins::SetMut,
    traits::{FlexWrapper, IntoWrapper, PyWrapper},
};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    basic::CompareOp,
    prelude::*,
    types::{PyDict, PyIterator, PyNone, PyNotImplemented, PySet},
};
use pyo3_ext::{
    prelude::*,
    types::{PyAbstractSet, PyCmpOut},
};
use tap::prelude::*;
#[derive(From, AsRef)]
#[pyclass(module = "pyochain.collections",frozen, generic, extends=abc::PyoMutableSet)]
pub struct StableSet(Py<PyDict>);
#[pymethods]
impl StableSet {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref()
            .bind(py)
            .keys()
            .pipe(|repr| Self::get_repr(&repr))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).len()
    }

    fn __contains__(&self, item: Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(item.py()).contains(item)
    }

    fn __richcmp__<'py>(&self, other: &Bound<'py, PyAny>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = other.py();
        let inner = self.as_ref().bind(py);
        other.cast::<PyAbstractSet>().ok().map_or_else(
            || PyNotImplemented::from_cmp(py),
            |abc_set| {
                inner
                    .keys_view()
                    .rich_compare_bool(abc_set, op)
                    .map(Either::Left)
            },
        )
    }

    fn add(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        self.as_ref().bind(py).set_item(value, PyNone::get(py))
    }

    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().bind(py).copy().and_then(Self::wrap)
    }

    fn discard(&self, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(value.py()).del_item(value)
    }

    #[pyo3(signature = (other, /))]
    fn intersection<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, SetMut>> {
        let py = other.py();
        self.as_ref()
            .bind(py)
            .keys_view()
            .bitand(other)
            .map(|x| unsafe { x.cast_into_unchecked::<PySet>() })?
            .into_wrapper()
    }

    #[pyo3(signature = (other, /))]
    fn union<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, SetMut>> {
        let py = other.py();
        self.as_ref()
            .bind(py)
            .keys_view()
            .bitor(other)
            .map(|x| unsafe { x.cast_into_unchecked::<PySet>() })?
            .into_wrapper()
    }

    #[pyo3(signature = (other, /))]
    fn difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, SetMut>> {
        let py = other.py();
        self.as_ref()
            .bind(py)
            .keys_view()
            .sub(other)
            .map(|x| unsafe { x.cast_into_unchecked::<PySet>() })?
            .into_wrapper()
    }

    #[pyo3(signature = (other, /))]
    fn symmetric_difference<'py>(&self, other: Bound<'py, PyAny>) -> PyResult<Bound<'py, SetMut>> {
        let py = other.py();
        self.as_ref()
            .bind(py)
            .keys_view()
            .bitxor(other)
            .map(|x| unsafe { x.cast_into_unchecked::<PySet>() })?
            .into_wrapper()
    }
}
