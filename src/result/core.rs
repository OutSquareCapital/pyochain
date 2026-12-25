use crate::{
    abc::PyoIterator,
    result::{PyoErr, PyoOk},
};
use pyo3::{
    IntoPyObjectExt,
    exceptions::{PyBaseException, PyValueError},
    prelude::*,
    types::PyTuple,
};
use pyo3_ext::types::PyCmpOut;
use pyochain_macros::py_abc;
use tap::Pipe;
#[py_abc(PyoOk, PyoErr)]
pub(super) trait ResultMethods: Sized {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool>;
    fn __ne__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        self.__eq__(other)?.map_left(|eq| !eq).pipe(Ok)
    }
    fn flatten(slf: Bound<'_, Self>) -> Bound<'_, PyAny>;
    fn is_ok(&self) -> bool;
    fn is_err(&self) -> bool;
    #[pyo3(name = "iter")]
    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>>;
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
        Ok(value) => value.unbind().pipe(PyoOk::new).into_bound_py_any(py),
        Err(err) if err.is_instance(py, exceptions) => err
            .into_value(py)
            .into_any()
            .pipe(PyoErr::new)
            .into_bound_py_any(py),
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
