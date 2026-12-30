use crate::{
    abc::PyoIterator,
    iterators,
    option::{PyNull, PySome},
    result::{
        PyoOk,
        core::{ResultMethods, ResultUnwrapError, format_err_value},
    },
};
use either::Either;
use pyderive::*;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    prelude::*,
    types::{PyDict, PyNotImplemented, PyString, PyTuple, PyType},
};
use pyo3_ext::{args::CallConcat, prelude::FromCmp, tuple, types::PyCmpOut};
use pyochain_macros::try_cast;
use tap::prelude::*;
/// Err(error) - Result variant containing an error value
#[derive(PyMatchArgs)]
#[pyclass(module = "pyochain.result", frozen, name = "Err", generic)]
pub struct PyoErr {
    #[pyo3(get)]
    pub error: Py<PyAny>,
}
impl<T: Into<Py<PyAny>>> From<T> for PyoErr {
    fn from(value: T) -> Self {
        Self::new(value.into())
    }
}
#[pymethods]
impl PyoErr {
    #[new]
    pub fn new(error: Py<PyAny>) -> Self {
        PyoErr { error }
    }
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, (Py<PyAny>,)) {
        (Self::type_object(py), (self.error.clone_ref(py),))
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let error_repr = self.error.bind(py).repr()?;
        Ok(format!("Err({error_repr})"))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        tuple!(
            1_u8.into_pyobject(py)?.into_any(),
            self.error.clone_ref(py).into_bound(py).into_any()
        )?
        .hash()
    }
    #[allow(clippy::unused_self)]
    fn ok(&self, py: Python<'_>) -> Py<PyNull> {
        PyNull::get(py)
    }

    fn err(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error.clone_ref(py).conv::<PySome>().into_py_any(py)
    }

    fn unwrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let err_repr = format_err_value(self.error.bind(py))?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "called `unwrap` on an `Err`: {err_repr}"
        )))
    }

    fn expect(&self, msg: &Bound<'_, PyString>) -> PyResult<Py<PyAny>> {
        let err_repr = format_err_value(self.error.bind(msg.py()))?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "{msg}: {err_repr}"
        )))
    }

    fn expect_err(&self, msg: &Bound<'_, PyAny>) -> Py<PyAny> {
        self.error.clone_ref(msg.py())
    }
    #[allow(clippy::unused_self)]
    fn unwrap_or(&self, default: Py<PyAny>) -> Py<PyAny> {
        default
    }

    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call1((&self.error,))?.unbind().pipe(Ok)
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn and_(&self, resb: &Bound<'_, PyAny>) -> Self {
        self.error.clone_ref(resb.py()).pipe(Self::new)
    }
    #[allow(clippy::unused_self)]
    fn or_(&self, rese: &Bound<'_, PyAny>) -> Py<PyAny> {
        rese.to_owned().unbind()
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    #[allow(unused_variables)]
    #[pyo3(signature = (func, *exceptions))]
    fn and_then_try(&self, func: &Bound<'_, PyAny>, exceptions: &Bound<'_, PyTuple>) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn or_else(&self, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call1((&self.error,))?.unbind().pipe(Ok)
    }

    fn map_star(&self, func: &Bound<'_, PyAny>) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn unwrap_err(&self, py: Python<'_>) -> Py<PyAny> {
        self.error.clone_ref(py)
    }
    #[allow(clippy::unused_self, unused_variables)]
    #[pyo3(signature = (pred, *args, **kwargs))]
    fn is_ok_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> bool {
        false
    }

    #[pyo3(signature = (pred, *args, **kwargs))]
    fn is_err_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        pred.call_concat((self.error.bind(pred.py()), args), kwargs)?
            .is_truthy()
    }

    #[pyo3(signature = (func, *args, **kwargs))]
    fn map_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        func.call_concat((self.error.bind(func.py()), args), kwargs)?
            .conv::<PyoErr>()
            .pipe(Ok)
    }

    #[pyo3(signature = (func, *args, **kwargs))]
    fn inspect_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let py = func.py();
        func.call_concat((self.error.bind(py), args), kwargs)?;
        self.error.clone_ref(py).pipe(Self::new).pipe(Ok)
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error
            .clone_ref(py)
            .pipe(Self::new)
            .into_py_any(py)?
            .pipe(PySome::new)
            .into_py_any(py)
    }
    #[allow(clippy::unused_self, unused_variables)]
    #[pyo3(signature = (default, func, *args, **kwargs))]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Py<PyAny> {
        default.to_owned().unbind()
    }

    fn map_or_else(&self, _ok: &Bound<'_, PyAny>, err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        err.call1((&self.error,))?.unbind().pipe(Ok)
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn filter(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (f, *args, **kwargs))]
    fn inspect(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        self.error.clone_ref(f.py()).pipe(Self::new)
    }
    fn swap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error.clone_ref(py).conv::<PyoOk>().into_py_any(py)
    }
}

impl ResultMethods for PyoErr {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        try_cast! {
            match other {
                CaseExact::PyoErr(err) => self.error.bind(py).eq(&err.get().error).map(Either::Left),
                CaseExact::PyoOk(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }
    fn flatten(slf: Bound<'_, Self>) -> Bound<'_, PyAny> {
        slf.into_any()
    }

    fn is_ok(&self) -> bool {
        false
    }

    fn is_err(&self) -> bool {
        true
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        iterators::empty(py).map(Bound::into_super)
    }
}
