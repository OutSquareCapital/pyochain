use crate::{
    abc::PyoIterator,
    result::{PyoErr, PyoOk},
};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyBaseException, PyValueError},
    prelude::*,
    types::{PyDict, PyString, PyTuple, PyType},
};
use pyo3_ext::types::PyCmpOut;
use pyochain_macros::py_abc;
use tap::prelude::*;
#[py_abc(PyoOk, PyoErr)]
pub(super) trait ResultMethods: Sized {
    type OnOk<T>;
    type OnErr<T>;
    type AndThen<'py>;
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, (Py<PyAny>,));
    fn __repr__(&self, py: Python<'_>) -> PyResult<String>;
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize>;
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool>;
    fn __ne__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.__eq__(other)?.map_left(|eq| !eq).pipe(Ok)
    }
    fn flatten(slf: Bound<'_, Self>) -> Bound<'_, PyAny>;
    fn is_ok(&self) -> bool;
    fn is_err(&self) -> bool;
    #[pyo3(name = "iter")]
    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>>;
    fn unwrap(&self, py: Python<'_>) -> Self::OnErr<Py<PyAny>>;
    #[pyo3(signature = (msg, /))]
    fn expect(&self, msg: &Bound<'_, PyString>) -> Self::OnErr<Py<PyAny>>;
    fn unwrap_err(&self, py: Python<'_>) -> Self::OnOk<Py<PyAny>>;
    #[pyo3(signature = (msg, /))]
    fn expect_err(&self, msg: &Bound<'_, PyAny>) -> Self::OnOk<Py<PyAny>>;
    #[pyo3(signature = (default, /))]
    fn unwrap_or(&self, default: &Bound<'_, PyAny>) -> Py<PyAny>;
    #[pyo3(signature = (f, /, *args, **kwargs))]
    fn unwrap_or_else(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<Py<PyAny>>;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn map<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnOk<Bound<'py, Self>>;
    #[pyo3(signature = (func, /))]
    fn map_star<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
    ) -> Self::OnOk<Bound<'py, Self>>;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn map_err<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnErr<Bound<'py, Self>>;
    #[pyo3(signature = (default, func, /, *args, **kwargs))]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<Py<PyAny>>;
    #[pyo3(signature = (ok, err, /))]
    fn map_or_else(&self, ok: &Bound<'_, PyAny>, err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>>;
    #[pyo3(signature = (f, /, *args, **kwargs))]
    fn inspect<'py>(
        slf: Bound<'py, Self>,
        f: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnOk<Bound<'py, Self>>;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn inspect_err<'py>(
        slf: Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnErr<Bound<'py, Self>>;
    #[pyo3(signature = (func, /, *args, **kwargs))]
    fn and_then<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::AndThen<'py>;
    #[pyo3(signature = (func, /))]
    fn and_then_star<'py>(slf: &Bound<'py, Self>, func: &Bound<'py, PyAny>) -> Self::AndThen<'py>;
    #[pyo3(signature = (func, /, *exceptions))]
    fn and_then_try<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        exceptions: &Bound<'py, PyTuple>,
    ) -> Self::AndThen<'py>;
    #[pyo3(signature = (pred, /, *args, **kwargs))]
    fn is_ok_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<bool>;
    #[pyo3(signature = (pred, /, *args, **kwargs))]
    fn is_err_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<bool>;
    fn transpose(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>>;
    fn swap(&self, py: Python<'_>) -> PyResult<Py<PyAny>>;
}
/// Exception raised when unwrapping fails on Result types
#[pyclass(module = "pyochain.result",frozen, extends = PyValueError)]
pub struct ResultUnwrapError;
#[pymethods]
impl ResultUnwrapError {
    #[new]
    fn new(_exc_arg: &Bound<'_, PyAny>) -> Self {
        ResultUnwrapError
    }
}

/// Result[T, E] - Generic Result type with Ok and Err variants for Python typing
#[pyclass(module = "pyochain.result", frozen, name = "Result", generic)]
pub struct PyochainResult;
#[pyclass(module = "pyochain.result", frozen, name = "ResultType", generic)]
pub struct PyochainResultType;

pub fn catch<'py>(
    res: PyResult<Bound<'py, PyAny>>,
    exceptions: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = exceptions.py();
    match res {
        Ok(value) => value.conv::<PyoOk>().into_bound_py_any(py),
        Err(err) if err.is_instance(py, exceptions) => {
            err.into_value(py).conv::<PyoErr>().into_bound_py_any(py)
        }
        Err(err) => Err(err),
    }
}

pub(super) fn format_err_value(error: &Bound<'_, PyAny>) -> PyResult<String> {
    if error.is_instance_of::<PyBaseException>() {
        let error_type = error.get_type();
        let module_name = error_type.getattr("__module__")?.extract::<String>()?;
        let type_name = error_type.getattr("__qualname__")?.extract::<String>()?;
        let display_name = match module_name.as_str() {
            "builtins" => type_name,
            _ => format!("{module_name}.{type_name}"),
        };
        let error_message = error.str()?.extract::<String>()?;
        if error_message.is_empty() {
            Ok(display_name)
        } else {
            Ok(format!("{display_name}: {error_message}"))
        }
    } else {
        error.repr()?.extract::<String>()
    }
}
