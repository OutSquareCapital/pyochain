use crate::abc::PyoIterator;
use crate::iterators;
use crate::option::{
    PySome,
    core::{OptionMethods, OptionUnwrapError},
};
use crate::result::{PyoErr, PyoOk};
use either::Either;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    prelude::*,
    sync::PyOnceLock,
    types::{PyDict, PyNone, PyNotImplemented},
    types::{PyTuple, PyType},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::try_cast;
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

impl OptionMethods for PyNull {
    type Obj = Py<PyAny>;
    type Pred = bool;
    type Value = PyResult<Py<PyAny>>;
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        try_cast! {
            match other {
                CaseExact::PyNull(_) | CaseExact::PyNone(_) => Ok(Either::Left(true)),
                CaseExact::PySome(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(other.py()),
            }
        }
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyNone::get(py).as_any().hash()
    }
    fn expect(&self, msg: &Bound<'_, PyAny>) -> Self::Value {
        let msg = format!("{msg} (called `expect` on a `None`)");
        Err(PyErr::new::<OptionUnwrapError, _>(msg))
    }
    fn is_some(&self) -> bool {
        false
    }

    fn is_none(&self) -> bool {
        true
    }
    fn unwrap(&self, _: Python<'_>) -> Self::Value {
        let msg = "called `unwrap` on a `None`";
        Err(PyErr::new::<OptionUnwrapError, _>(msg))
    }
    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> Self::Value {
        f.call0()?.unbind().pipe(Ok)
    }
    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
        default
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        iterators::empty(py).map(Bound::into_super)
    }

    #[allow(unused_variables)]
    fn is_some_and(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred {
        false
    }
    #[allow(unused_variables)]
    fn is_none_or(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred {
        true
    }
    #[allow(unused_variables)]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        Self::get(func.py()).into_any()
    }
    fn and_(&self, optb: &Bound<'_, PyAny>) -> Py<PyAny> {
        Self::get(optb.py()).into_any()
    }
    #[allow(unused_variables)]
    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        Self::get(func.py()).into_any()
    }
    #[allow(unused_variables)]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        default.to_owned().unbind()
    }
    #[allow(unused_variables)]
    fn map_or_else(&self, default: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        default.call0()?.unbind().pipe(Ok)
    }
    #[allow(unused_variables)]
    fn filter(
        slf: &Bound<'_, Self>,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        Self::get(predicate.py()).into_any()
    }
    fn flatten(&self, py: Python<'_>) -> Py<PyAny> {
        Self::get(py).into_any()
    }
    #[allow(unused_variables)]
    fn inspect(
        slf: Bound<'_, Self>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        slf.into_any().unbind()
    }
    fn map_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj {
        Self::get(func.py()).into_any()
    }
    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj {
        Self::get(func.py()).into_any()
    }
    fn zip(&self, other: &Bound<'_, PyAny>) -> Self::Obj {
        Self::get(other.py()).into_any()
    }
    fn zip_with(&self, other: &Bound<'_, PyAny>, _f: &Bound<'_, PyAny>) -> Self::Obj {
        Self::get(other.py()).into_any()
    }
    fn reduce(
        _slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        _func: &Bound<'_, PyAny>,
    ) -> Self::Obj {
        other.to_owned().unbind()
    }
    fn xor(_slf: &Bound<'_, Self>, optb: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if optb.is_null() {
            let py = optb.py();
            Self::get(py).into_py_any(py)
        } else {
            optb.clone().unbind().pipe(Ok)
        }
    }
    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::get(py).conv::<PyoOk>().into_py_any(py)
    }

    fn eq(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred {
        slf.is(other)
    }

    fn ne(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred {
        !slf.is(other)
    }
    fn unwrap_or_none(&self, py: Python<'_>) -> Py<PyAny> {
        py.None()
    }
}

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

    #[allow(clippy::unused_self)]
    #[pyo3(signature = (optb, /))]
    fn or_(&self, optb: Py<PyAny>) -> Py<PyAny> {
        optb
    }
    #[allow(clippy::unused_self)]
    #[pyo3(signature = (f, /))]
    fn or_else(&self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call0()?.unbind().pipe(Ok)
    }
    #[allow(clippy::unused_self)]
    #[pyo3(signature = (err, /))]
    fn ok_or(&self, err: &Bound<'_, PyAny>) -> PyoErr {
        err.to_owned().into()
    }
    #[allow(clippy::unused_self)]
    #[pyo3(signature = (err, /))]
    fn ok_or_else(&self, err: &Bound<'_, PyAny>) -> PyResult<PyoErr> {
        err.call0()?.conv::<PyoErr>().pipe(Ok)
    }
    #[allow(clippy::unused_self)]
    fn unzip(&self, py: Python<'_>) -> (Py<Self>, Py<Self>) {
        let none = Self::get(py);
        (none.clone_ref(py), none)
    }
    #[allow(clippy::unused_self)]
    fn __repr__(&self) -> &'static str {
        "NONE"
    }
}
