use crate::{
    option::{PyNull, PySome},
    result::{PyoErr, PyoOk},
};
use pyo3::{
    IntoPyObjectExt,
    prelude::*,
    types::{PyDict, PyTuple},
};
use pyo3_ext::prelude::*;
use tap::prelude::*;

#[pyclass(module = "pyochain.mixins", frozen, subclass, name = "Pipe")]
pub struct PyoPipe;

#[pymethods]
impl PyoPipe {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }
}

#[pyclass(module = "pyochain.mixins", frozen, subclass, name = "Tap")]
pub struct PyoTap;
#[pymethods]
impl PyoTap {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }
}
#[pyclass(module = "pyochain.mixins", frozen, subclass)]
pub struct Fluent;

#[pymethods]
impl Fluent {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }
}
#[pyclass(module = "pyochain.mixins", frozen, subclass)]
pub struct Checkable;
#[pymethods]
impl Checkable {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        Self
    }
    #[pyo3(signature = (func, *args, **kwargs))]
    fn then(
        slf: &Bound<'_, Self>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();

        if slf.is_truthy()? {
            func.call_concat((slf.as_any(), args), kwargs)?
                .unbind()
                .pipe(PySome::new)
                .into_py_any(py)
        } else {
            PyNull::get(py).into_py_any(py)
        }
    }

    fn then_some(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is_truthy()? {
            slf.to_owned()
                .unbind()
                .into_any()
                .pipe(PySome::new)
                .into_py_any(py)
        } else {
            PyNull::get(py).into_py_any(py)
        }
    }

    fn ok_or(slf: &Bound<'_, Self>, err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is_truthy()? {
            slf.to_owned()
                .unbind()
                .into_any()
                .pipe(PyoOk::new)
                .into_py_any(py)
        } else {
            err.to_owned().unbind().pipe(PyoErr::new).into_py_any(py)
        }
    }
    fn err_or(slf: &Bound<'_, Self>, err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is_truthy()? {
            slf.to_owned()
                .unbind()
                .into_any()
                .pipe(PyoErr::new)
                .into_py_any(py)
        } else {
            err.to_owned().unbind().pipe(PyoOk::new).into_py_any(py)
        }
    }
    #[pyo3(signature = (func, *args, **kwargs))]
    fn ok_or_else(
        slf: &Bound<'_, Self>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is_truthy()? {
            slf.to_owned()
                .unbind()
                .into_any()
                .pipe(PyoOk::new)
                .into_py_any(py)
        } else {
            func.call_concat((slf.as_any(), args), kwargs)?
                .unbind()
                .pipe(PyoErr::new)
                .into_py_any(py)
        }
    }
    #[pyo3(signature = (func, *args, **kwargs))]
    fn err_or_else(
        slf: &Bound<'_, Self>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        if slf.is_truthy()? {
            slf.to_owned()
                .unbind()
                .into_any()
                .pipe(PyoErr::new)
                .into_py_any(py)
        } else {
            func.call_concat((slf.as_any(), args), kwargs)?
                .unbind()
                .pipe(PyoOk::new)
                .into_py_any(py)
        }
    }
}
