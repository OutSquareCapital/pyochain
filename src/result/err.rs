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
    #[allow(clippy::unused_self)]
    fn ok(&self, py: Python<'_>) -> Py<PyNull> {
        PyNull::get(py)
    }

    fn err(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error.clone_ref(py).conv::<PySome>().into_py_any(py)
    }

    #[pyo3(signature = (resb, /))]
    fn and_(&self, resb: &Bound<'_, PyAny>) -> Self {
        self.error.clone_ref(resb.py()).pipe(Self::new)
    }
    #[allow(clippy::unused_self)]
    #[pyo3(signature = (rese, /))]
    fn or_(&self, rese: &Bound<'_, PyAny>) -> Py<PyAny> {
        rese.to_owned().unbind()
    }

    #[pyo3(signature = (f, /, *args, **kwargs))]
    fn or_else(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        f.call_concat((self.error.bind(f.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }
}

impl ResultMethods for PyoErr {
    type OnOk<T> = T;
    type OnErr<T> = PyResult<T>;
    type AndThen<'py> = Self;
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

    fn unwrap(&self, py: Python<'_>) -> Self::OnErr<Py<PyAny>> {
        let err_repr = format_err_value(self.error.bind(py))?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "called `unwrap` on an `Err`: {err_repr}"
        )))
    }

    fn expect(&self, msg: &Bound<'_, PyString>) -> Self::OnErr<Py<PyAny>> {
        let err_repr = format_err_value(self.error.bind(msg.py()))?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "{msg}: {err_repr}"
        )))
    }

    fn unwrap_err(&self, py: Python<'_>) -> Self::OnOk<Py<PyAny>> {
        self.error.clone_ref(py)
    }

    fn expect_err(&self, msg: &Bound<'_, PyAny>) -> Self::OnOk<Py<PyAny>> {
        self.error.clone_ref(msg.py())
    }

    fn unwrap_or(&self, default: &Bound<'_, PyAny>) -> Py<PyAny> {
        default.to_owned().unbind()
    }

    fn unwrap_or_else(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<Py<PyAny>> {
        f.call_concat((self.error.bind(f.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    #[allow(unused_variables)]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<Self> {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn map_star(&self, func: &Bound<'_, PyAny>) -> Self::OnOk<Self> {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn map_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<Self> {
        func.call_concat((self.error.bind(func.py()), args), kwargs)?
            .conv::<PyoErr>()
            .pipe(Ok)
    }

    #[allow(unused_variables)]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<Py<PyAny>> {
        default.to_owned().unbind()
    }

    fn map_or_else(&self, _ok: &Bound<'_, PyAny>, err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        err.call1((&self.error,))?.unbind().pipe(Ok)
    }

    #[allow(unused_variables)]
    fn inspect(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<Self> {
        self.error.clone_ref(f.py()).pipe(Self::new)
    }

    fn inspect_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<Self> {
        let py = func.py();
        func.call_concat((self.error.bind(py), args), kwargs)?;
        self.error.clone_ref(py).pipe(Self::new).pipe(Ok)
    }

    #[allow(unused_variables)]
    fn and_then<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::AndThen<'py> {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    fn and_then_star<'py>(&self, func: &Bound<'py, PyAny>) -> Self::AndThen<'py> {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    #[allow(unused_variables)]
    fn and_then_try<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        exceptions: &Bound<'py, PyTuple>,
    ) -> Self::AndThen<'py> {
        self.error.clone_ref(func.py()).pipe(Self::new)
    }

    #[allow(unused_variables)]
    fn is_ok_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<bool> {
        false
    }

    fn is_err_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<bool> {
        pred.call_concat((self.error.bind(pred.py()), args), kwargs)?
            .is_truthy()
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error
            .clone_ref(py)
            .pipe(Self::new)
            .into_py_any(py)?
            .pipe(PySome::new)
            .into_py_any(py)
    }

    fn swap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.error.clone_ref(py).conv::<PyoOk>().into_py_any(py)
    }
}
