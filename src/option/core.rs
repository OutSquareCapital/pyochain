use crate::{
    abc::PyoIterator,
    option::{none::PyNull, some::PySome},
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use pyo3_ext::types::PyCmpOut;
use pyochain_macros::py_abc;

/// Exception raised when unwrapping fails on Option types
#[pyclass(module = "pyochain.option",frozen, extends = PyValueError)]
pub struct OptionUnwrapError;
#[pymethods]
impl OptionUnwrapError {
    #[new]
    fn new(_exc_arg: &Bound<'_, PyAny>) -> Self {
        OptionUnwrapError
    }
}

/// Option[T] - Generic Option type with Some and None variants for Python typing
#[pyclass(module = "pyochain.option", frozen, name = "Option", generic)]
pub struct PyochainOption;

#[pyclass(module = "pyochain.option", frozen, name = "OptionType", generic)]
pub struct PyochainOptionType;
#[py_abc(PySome, PyNull)]
pub(super) trait OptionMethods: Sized {
    type Obj;
    type Pred;
    type Value;
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool>;
    fn __bool__(&self) -> PyResult<bool> {
        let msg = "Option instances cannot be used in boolean contexts for implicit `Some|None` value checking. Use is_some() or is_none() instead.";
        Err(PyTypeError::new_err(msg))
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize>;
    fn is_some(&self) -> bool;
    fn is_none(&self) -> bool;
    #[pyo3(signature = (msg, /))]
    fn expect(&self, msg: &Bound<'_, PyAny>) -> Self::Value;
    fn unwrap(&self, py: Python<'_>) -> Self::Value;
    #[pyo3(signature = (f, /))]
    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> Self::Value;
    #[pyo3(signature = (default, /))]
    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny>;
    #[pyo3(name = "iter")]
    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>>;
    #[pyo3(signature = (predicate, /, *args, **kwargs))]
    fn is_some_and(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn is_none_or(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj;
    #[pyo3(signature = (optb, /))]
    fn and_(&self, optb: &Bound<'_, PyAny>) -> Py<PyAny>;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj;
    #[pyo3(signature = (default, f, /, *args, **kwargs))]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj;
    #[pyo3(signature = (default, f, /))]
    fn map_or_else(&self, default: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>>;
    #[pyo3(signature = (predicate, /, *args, **kwargs))]
    fn filter(
        slf: &Bound<'_, Self>,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj;
    fn flatten(&self, py: Python<'_>) -> Py<PyAny>;
    #[pyo3(signature = (f, /, *args, **kwargs))]
    fn inspect(
        slf: Bound<'_, Self>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj;
    #[pyo3(signature = (func, /))]
    fn map_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj;
    #[pyo3(signature = (func, /))]
    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj;
    #[pyo3(signature = (other, /))]
    fn zip(&self, other: &Bound<'_, PyAny>) -> Self::Obj;
    #[pyo3(signature = (other, f, /))]
    fn zip_with(&self, other: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> Self::Obj;
    #[pyo3(signature = (other, func, /))]
    fn reduce(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
    ) -> Self::Obj;
    #[pyo3(signature = (optb, /))]
    fn xor(slf: &Bound<'_, Self>, optb: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>>;
    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>>;
    #[pyo3(signature = (other, /))]
    fn eq(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred;
    #[pyo3(signature = (other, /))]
    fn ne(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred;
    fn unwrap_or_none(&self, py: Python<'_>) -> Py<PyAny>;
}
