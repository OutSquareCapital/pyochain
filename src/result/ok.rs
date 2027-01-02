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
use tap::prelude::*;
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

    fn ok(&self, py: Python<'_>) -> PySome {
        self.value.clone_ref(py).into()
    }
    #[allow(clippy::unused_self)]
    fn err(&self, py: Python<'_>) -> Py<PyNull> {
        PyNull::get(py)
    }

    #[allow(clippy::unused_self)]
    #[pyo3(signature = (resb, /))]
    fn and_(&self, resb: &Bound<'_, PyAny>) -> Py<PyAny> {
        resb.to_owned().unbind()
    }

    #[allow(unused_variables)]
    #[pyo3(signature = (rese, /))]
    fn or_<'py>(slf: Bound<'py, Self>, rese: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    #[allow(unused_variables)]
    #[pyo3(signature = (f, /, *args, **kwargs))]
    fn or_else<'py>(
        slf: Bound<'py, Self>,
        f: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Bound<'py, Self> {
        slf
    }
}

impl ResultMethods for PyoOk {
    type OnOk<T> = PyResult<T>;
    type OnErr<T> = T;
    type AndThen<'py> = PyResult<Bound<'py, PyAny>>;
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

    fn unwrap(&self, py: Python<'_>) -> Self::OnErr<Py<PyAny>> {
        self.value.clone_ref(py)
    }

    fn expect(&self, msg: &Bound<'_, PyString>) -> Self::OnErr<Py<PyAny>> {
        self.value.clone_ref(msg.py())
    }

    fn unwrap_err(&self, _: Python<'_>) -> Self::OnOk<Py<PyAny>> {
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(
            "called `unwrap_err` on Ok",
        ))
    }

    fn expect_err(&self, msg: &Bound<'_, PyAny>) -> Self::OnOk<Py<PyAny>> {
        let ok_repr = self.value.bind(msg.py()).repr()?;
        Err(pyo3::PyErr::new::<ResultUnwrapError, _>(format!(
            "{msg}: expected Err, got Ok({ok_repr})"
        )))
    }

    fn unwrap_or(&self, default: &Bound<'_, PyAny>) -> Py<PyAny> {
        self.value.clone_ref(default.py())
    }

    #[allow(unused_variables)]
    fn unwrap_or_else(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<Py<PyAny>> {
        self.value.clone_ref(f.py())
    }

    fn map<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnOk<Bound<'py, Self>> {
        let py = func.py();
        func.call_concat((slf.get().value.bind(py), args), kwargs)?
            .unbind()
            .pipe(Self::new)
            .pipe(|ok| Bound::new(py, ok))
    }

    fn map_star<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
    ) -> Self::OnOk<Bound<'py, Self>> {
        let py = func.py();
        slf.get()
            .value
            .bind(py)
            .cast::<PyTuple>()?
            .pipe(|x| func.call1(x))?
            .unbind()
            .pipe(Self::new)
            .pipe(|ok| Bound::new(py, ok))
    }

    #[allow(unused_variables)]
    fn map_err<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnErr<Bound<'py, Self>> {
        slf.to_owned()
    }

    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<Py<PyAny>> {
        func.call_concat((self.value.bind(default.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    fn map_or_else(&self, ok: &Bound<'_, PyAny>, _err: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        ok.call1((&self.value,))?.unbind().pipe(Ok)
    }

    fn inspect<'py>(
        slf: Bound<'py, Self>,
        f: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnOk<Bound<'py, Self>> {
        f.call_concat((slf.get().value.bind(f.py()), args), kwargs)?;
        Ok(slf)
    }

    #[allow(unused_variables)]
    fn inspect_err<'py>(
        slf: Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::OnErr<Bound<'py, Self>> {
        slf
    }

    fn and_then<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> Self::AndThen<'py> {
        func.call_concat((slf.get().value.bind(func.py()), args), kwargs)
    }

    fn and_then_star<'py>(slf: &Bound<'py, Self>, func: &Bound<'py, PyAny>) -> Self::AndThen<'py> {
        slf.get()
            .value
            .bind(func.py())
            .cast::<PyTuple>()?
            .pipe(|x| func.call1(x))
    }

    fn and_then_try<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
        exceptions: &Bound<'py, PyTuple>,
    ) -> Self::AndThen<'py> {
        func.call1((&slf.get().value,))
            .pipe(|res| catch(res, exceptions))
    }

    fn is_ok_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnOk<bool> {
        pred.call_concat((self.value.bind(pred.py()), args), kwargs)?
            .is_truthy()
    }

    #[allow(unused_variables)]
    fn is_err_and(
        &self,
        pred: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::OnErr<bool> {
        false
    }

    fn transpose(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        match slf.get().value.bind(py).cast_exact::<PySome>().ok() {
            Some(some_ref) => some_ref
                .get()
                .value
                .clone_ref(py)
                .pipe(Self::new)
                .into_py_any(py)?
                .conv::<PySome>()
                .into_py_any(py),
            None => PyNull::get(py).into_py_any(py),
        }
    }

    fn swap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.value.clone_ref(py).conv::<PyoErr>().into_py_any(py)
    }
}
