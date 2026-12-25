use crate::option::core::OptionUnwrapError;
use crate::result::{PyoErr, PyoOk};
use pyo3::types::PyDict;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    prelude::*,
    sync::PyOnceLock,
    types::{PyTuple, PyType},
};
use tap::prelude::*;

/// Singleton for NONE - initialized once per Python interpreter
pub static NONE: PyOnceLock<Py<PyNull>> = PyOnceLock::new();
/// Trait to check if a `PyAny` is the NONE singleton
pub trait IsNull<'py> {
    fn is_null(&self) -> bool;
}
impl IsNull<'_> for Bound<'_, PyAny> {
    #[inline]
    fn is_null(&self) -> bool {
        self.as_ptr() == PyNull::get_ref(self.py()).as_ptr()
    }
}
#[pyclass(module = "pyochain.option", frozen, name = "Null")]
pub struct PyNull;

impl PyNull {
    #[inline]
    pub fn get(py: Python<'_>) -> Py<Self> {
        Self::get_ref(py).clone_ref(py)
    }
    #[inline]
    pub fn get_ref<'a>(py: Python<'_>) -> &'a Py<Self> {
        NONE.get(py).expect("NONE singleton not initialized")
    }
    #[inline]
    pub fn get_any_ok(py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::get(py).into_any().pipe(Ok)
    }
}
#[pymethods]
impl PyNull {
    #[new]
    fn new(py: Python<'_>) -> Py<Self> {
        Self::get(py)
    }

    #[allow(clippy::unused_self)]
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, Bound<'py, PyTuple>) {
        (Self::type_object(py), PyTuple::empty(py))
    }

    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (predicate, *args, **kwargs))]
    fn is_some_and(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> bool {
        false
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn is_none_or(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> bool {
        true
    }
    #[allow(clippy::unused_self)]
    fn unwrap(&self) -> PyResult<Py<PyAny>> {
        Err(PyErr::new::<OptionUnwrapError, _>(
            "called `unwrap` on a `None`",
        ))
    }
    #[allow(clippy::unused_self)]
    fn expect(&self, msg: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Err(PyErr::new::<OptionUnwrapError, _>(format!(
            "{msg} (called `expect` on a `None`)"
        )))
    }
    #[allow(clippy::unused_self)]
    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call0()?.unbind().pipe(Ok)
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<Self> {
        Self::get(func.py())
    }
    #[allow(clippy::unused_self)]
    fn and_(&self, optb: &Bound<'_, PyAny>) -> Py<Self> {
        Self::get(optb.py())
    }
    #[allow(clippy::unused_self)]
    fn or_(&self, optb: Py<PyAny>) -> Py<PyAny> {
        optb
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<Self> {
        Self::get(func.py())
    }
    #[allow(clippy::unused_self)]
    fn or_else(&self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call0()?.unbind().pipe(Ok)
    }
    #[allow(clippy::unused_self)]
    fn ok_or(&self, err: &Bound<'_, PyAny>) -> PyoErr {
        err.to_owned().unbind().pipe(PyoErr::new)
    }
    #[allow(clippy::unused_self)]
    fn ok_or_else(&self, err: &Bound<'_, PyAny>) -> PyResult<PyoErr> {
        err.call0()?.unbind().pipe(PyoErr::new).pipe(Ok)
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (default, f, *args, **kwargs))]
    fn map_or(
        &self,
        default: Py<PyAny>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<PyAny> {
        default
    }
    #[allow(clippy::unused_self)]
    #[allow(unused_variables)]
    fn map_or_else(&self, default: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        default.call0()?.unbind().pipe(Ok)
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (predicate, *args, **kwargs))]
    fn filter(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<Self> {
        Self::get(predicate.py())
    }
    #[allow(clippy::unused_self)]
    fn flatten(&self, py: Python<'_>) -> Py<Self> {
        Self::get(py)
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (f, *args, **kwargs))]
    fn inspect(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<Self> {
        Self::get(f.py())
    }
    #[allow(clippy::unused_self)]
    fn unzip(&self, py: Python<'_>) -> (Py<Self>, Py<Self>) {
        let none = Self::get(py);
        (none.clone_ref(py), none)
    }
    #[allow(clippy::unused_self)]
    fn map_star(&self, func: &Bound<'_, PyAny>) -> Py<Self> {
        Self::get(func.py())
    }
    #[allow(clippy::unused_self)]
    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> Py<Self> {
        Self::get(func.py())
    }
    #[allow(clippy::unused_self)]
    fn zip(&self, other: &Bound<'_, PyAny>) -> Py<Self> {
        Self::get(other.py())
    }
    #[allow(clippy::unused_self)]
    fn zip_with(&self, other: &Bound<'_, PyAny>, _f: &Bound<'_, PyAny>) -> Py<Self> {
        Self::get(other.py())
    }
    #[allow(clippy::unused_self)]
    fn reduce(&self, other: Py<PyAny>, _func: &Bound<'_, PyAny>) -> Py<PyAny> {
        other
    }
    #[allow(clippy::unused_self)]
    fn xor(&self, optb: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if optb.is_null() {
            let py = optb.py();
            Self::get(py).into_py_any(py)
        } else {
            optb.clone().unbind().pipe(Ok)
        }
    }
    #[allow(clippy::unused_self)]
    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::get(py).into_any().pipe(PyoOk::new).into_py_any(py)
    }

    fn eq(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
        slf.is(other)
    }

    fn ne(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
        !slf.is(other)
    }
    #[allow(clippy::unused_self)]
    fn unwrap_or_none(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }
    #[allow(clippy::unused_self)]
    fn __repr__(&self) -> &'static str {
        "NONE"
    }
}
