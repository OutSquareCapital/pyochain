use crate::{
    abc::PyoIterator,
    iterators,
    option::{PyNull, PySome},
    result::{
        PyoErr,
        core::{ResultMethods, ResultUnwrapError, catch},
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
use tap::Pipe;
#[derive(PyMatchArgs)]
#[pyclass(module = "pyochain.result", frozen, name = "Ok", generic)]
pub struct PyoOk {
    #[pyo3(get)]
    pub value: Py<PyAny>,
}
impl<T: Into<Py<PyAny>>> From<T> for PyoOk {
    fn from(value: T) -> Self {
        Self::new(value.into())
    }
}
#[pymethods]
impl PyoOk {
    #[new]
    pub fn new(value: Py<PyAny>) -> Self {
        PyoOk { value }
    }
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, (Py<PyAny>,)) {
        (Self::type_object(py), (self.value.clone_ref(py),))
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let value_repr = self.value.bind(py).repr()?;
        Ok(format!("Ok({value_repr})"))
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        tuple!(
            0_u8.into_pyobject(py)?.into_any(),
            self.value.clone_ref(py).into_bound(py).into_any(),
        )?
        .hash()
    }

    fn ok(&self, py: Python<'_>) -> PySome {
        self.value.clone_ref(py).pipe(PySome::new)
    }
    #[allow(clippy::unused_self)]
    fn err(&self, py: Python<'_>) -> Py<PyNull> {
        PyNull::get(py)
    }

    fn unwrap(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    fn expect(&self, msg: &Bound<'_, PyString>) -> Py<PyAny> {
        self.value.clone_ref(msg.py())
    }

    fn unwrap_or(&self, default: &Bound<'_, PyAny>) -> Py<PyAny> {
        self.value.clone_ref(default.py())
    }

    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> Py<PyAny> {
        self.value.clone_ref(f.py())
    }

    #[pyo3(signature = (func, *args, **kwargs))]
    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        func.call_concat((self.value.bind(func.py()), args), kwargs)?
            .unbind()
            .pipe(Self::new)
            .pipe(Ok)
    }
    #[allow(clippy::unused_self)]
    fn and_(&self, resb: &Bound<'_, PyAny>) -> Py<PyAny> {
        resb.to_owned().unbind()
    }

    fn or_(&self, rese: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.value.clone_ref(rese.py()).pipe(Self::new).pipe(Ok)
    }

    #[pyo3(signature = (func, *args, **kwargs))]
    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        func.call_concat((self.value.bind(func.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    #[pyo3(signature = (func, *exceptions))]
    fn and_then_try<'py>(
        &self,
        func: &Bound<'py, PyAny>,
        exceptions: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        func.call1((&self.value,))
            .pipe(|res| catch(res, exceptions))
    }

    fn or_else(&self, f: &Bound<'_, PyAny>) -> Self {
        self.value.clone_ref(f.py()).pipe(Self::new)
    }
    #[allow(clippy::unused_self)]
    fn unwrap_err(&self) -> PyResult<Py<PyAny>> {
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(
            "called `unwrap_err` on Ok",
        ))
    }

    fn expect_err(&self, msg: &Bound<'_, PyString>) -> PyResult<Py<PyAny>> {
        let ok_repr = self.value.bind(msg.py()).repr()?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "{msg}: expected Err, got Ok({ok_repr})"
        )))
    }

    fn map_star(&self, func: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.value
            .bind(func.py())
            .cast::<PyTuple>()?
            .pipe(|x| func.call1(x))?
            .unbind()
            .pipe(Self::new)
            .pipe(Ok)
    }

    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.value
            .bind(func.py())
            .cast::<PyTuple>()?
            .pipe(|x| func.call1(x))?
            .unbind()
            .pipe(Ok)
    }

    #[pyo3(signature = (pred, *args, **kwargs))]
    fn is_ok_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        pred.call_concat((self.value.bind(pred.py()), args), kwargs)?
            .is_truthy()
    }
    #[allow(unused_variables, clippy::unused_self)]
    #[pyo3(signature = (pred, *args, **kwargs))]
    fn is_err_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> bool {
        false
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn map_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        Self::new(self.value.clone_ref(func.py()))
    }
    #[allow(unused_variables)]
    #[pyo3(signature = (func, *args, **kwargs))]
    fn inspect_err(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        Self::new(self.value.clone_ref(func.py()))
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.value.bind(py).cast_exact::<PySome>().ok() {
            Some(some_ref) => some_ref
                .get()
                .value
                .clone_ref(py)
                .pipe(Self::new)
                .into_py_any(py)?
                .pipe(PySome::new)
                .into_py_any(py),
            None => PyNull::get(py).into_py_any(py),
        }
    }

    #[pyo3(signature = (default, func, *args, **kwargs))]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        func.call_concat((self.value.bind(default.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    fn map_or_else(&self, ok: &Bound<'_, PyAny>, _err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        ok.call1((&self.value,))?.unbind().pipe(Ok)
    }
    fn swap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.value.clone_ref(py).pipe(PyoErr::new).into_py_any(py)
    }

    #[pyo3(signature = (f, *args, **kwargs))]
    fn inspect(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let py = f.py();
        f.call_concat((self.value.bind(py), args), kwargs)?;
        self.value.clone_ref(py).pipe(Self::new).pipe(Ok)
    }
}

impl ResultMethods for PyoOk {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        try_cast! {
            match other {
                CaseExact::PyoOk(ok) => self.value.bind(py).eq(&ok.get().value).map(Either::Left),
                CaseExact::PyoErr(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }

    fn is_ok(&self) -> bool {
        true
    }

    fn is_err(&self) -> bool {
        false
    }

    fn flatten(slf: Bound<'_, Self>) -> Bound<'_, PyAny> {
        // For Ok[Result[T, E], E], the self.value IS the inner Result
        let py = slf.py();
        slf.get().value.clone_ref(py).into_bound(py)
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        self.value
            .clone_ref(py)
            .into_bound(py)
            .pipe(iterators::once)
            .map(Bound::into_super)
    }
}
