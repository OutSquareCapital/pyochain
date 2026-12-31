use crate::{
    abc::PyoIterator,
    option::{none::PyNull, some::PySome},
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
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
pub(super) trait OptionMethods {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool>;
    fn __bool__(&self) -> PyResult<bool> {
        let msg = "Option instances cannot be used in boolean contexts for implicit `Some|None` value checking. Use is_some() or is_none() instead.";
        Err(PyTypeError::new_err(msg))
    }
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize>;
    fn is_some(&self) -> bool;
    fn is_none(&self) -> bool;
    fn expect(&self, msg: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>>;
    fn unwrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>>;
    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny>;
    #[pyo3(name = "iter")]
    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>>;
}
