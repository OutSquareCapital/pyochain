use crate::abc::PyoIterator;
use crate::iterators;
use crate::option::{
    core::OptionMethods,
    none::{IsNull, PyNull},
};
use crate::result::{PyoErr, PyoOk};
use either::Either;
use pyo3::{
    IntoPyObjectExt, PyTypeInfo,
    prelude::*,
    types::{PyDict, PyNotImplemented},
    types::{PyTuple, PyType},
};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use pyochain_macros::try_cast;
use tap::prelude::*;
#[pyclass(module = "pyochain.option", frozen, name = "Some", generic)]
pub struct PySome {
    #[pyo3(get)]
    pub value: Py<PyAny>,
}

impl<T: Into<Py<PyAny>>> From<T> for PySome {
    fn from(value: T) -> Self {
        Self::new(value.into())
    }
}

impl OptionMethods for PySome {
    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        try_cast! {
            match other {
                CaseExact::PySome(some) => self.value.bind(py).eq(&some.get().value).map(Either::Left),
                CaseExact::PyNull(_) => Ok(Either::Left(false)),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }

    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        tuple!(
            0_u8.into_pyobject(py)?.into_any(),
            self.value.clone_ref(py).into_bound(py).into_any(),
        )?
        .hash()
    }
    fn expect(&self, msg: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.value.clone_ref(msg.py()).pipe(Ok)
    }
    fn is_some(&self) -> bool {
        true
    }

    fn is_none(&self) -> bool {
        false
    }

    fn unwrap(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.value.clone_ref(py).pipe(Ok)
    }
    fn unwrap_or<'py>(&self, default: Bound<'py, PyAny>) -> Bound<'py, PyAny> {
        let py = default.py();
        self.value.clone_ref(py).into_bound(py)
    }

    fn py_iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyoIterator>> {
        self.value
            .clone_ref(py)
            .into_bound(py)
            .pipe(iterators::once)
            .map(Bound::into_super)
    }
}
#[pymethods]
impl PySome {
    #[classattr]
    fn __match_args__() -> (&'static str,) {
        ("value",)
    }

    #[new]
    pub fn new(value: Py<PyAny>) -> Self {
        PySome { value }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, PyType>, (Py<PyAny>,)) {
        (Self::type_object(py), (self.value.clone_ref(py),))
    }

    #[pyo3(signature = (predicate, *args, **kwargs))]
    fn is_some_and(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        predicate
            .call_concat((self.value.bind(predicate.py()), args), kwargs)?
            .is_truthy()
    }

    #[pyo3(signature = (func, *args, **kwargs))]
    fn is_none_or(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<bool> {
        func.call_concat((self.value.bind(func.py()), args), kwargs)?
            .is_truthy()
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
    ) -> PyResult<Py<PyAny>> {
        let py = func.py();
        func.call_concat((self.value.bind(py), args), kwargs)?
            .unbind()
            .pipe(Self::new)
            .into_py_any(py)
    }
    #[allow(clippy::unused_self)]
    fn and_<'py, 'a>(&self, optb: &'a Bound<'py, PyAny>) -> &'a Bound<'py, PyAny> {
        optb
    }
    fn or_(&self, optb: &Bound<'_, PyAny>) -> Self {
        let py = optb.py();
        self.value.clone_ref(py).pipe(Self::new)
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

    fn or_else(&self, f: &Bound<'_, PyAny>) -> Self {
        let py = f.py();
        self.value.clone_ref(py).pipe(Self::new)
    }

    fn ok_or(&self, err: &Bound<'_, PyAny>) -> PyoOk {
        self.value.clone_ref(err.py()).into()
    }

    fn ok_or_else(&self, err: &Bound<'_, PyAny>) -> PyoOk {
        self.value.clone_ref(err.py()).into()
    }

    #[pyo3(signature = (default, f, *args, **kwargs))]
    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        f.call_concat((self.value.bind(default.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    #[allow(unused_variables)]
    fn map_or_else(&self, default: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call1((&self.value,))?.unbind().pipe(Ok)
    }

    #[pyo3(signature = (predicate, *args, **kwargs))]
    fn filter(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = predicate.py();
        if predicate
            .call_concat((self.value.bind(py), args), kwargs)?
            .is_truthy()?
        {
            self.value.clone_ref(py).pipe(Self::new).into_py_any(py)
        } else {
            PyNull::get_any_ok(py)
        }
    }

    fn flatten(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    #[pyo3(signature = (f, *args, **kwargs))]
    fn inspect(
        &self,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let py = f.py();
        f.call_concat((self.value.bind(py), args), kwargs)?;
        self.value.clone_ref(py).pipe(Self::new).into_py_any(py)
    }

    fn unzip(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (a, b) = self.value.bind(py).extract::<(Py<PyAny>, Py<PyAny>)>()?;
        Ok((Self::new(a).into_py_any(py)?, Self::new(b).into_py_any(py)?))
    }

    fn map_star(&self, func: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = func.py();

        Self::new(func.call1(self.value.bind(py).cast::<PyTuple>()?)?.unbind()).into_py_any(py)
    }
    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        func.call1(self.value.bind(func.py()).cast::<PyTuple>()?)?
            .unbind()
            .pipe(Ok)
    }

    fn zip(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if other.is_null() {
            return PyNull::get_any_ok(py);
        }
        tuple!(
            self.value.bind(py).clone(),
            other.cast_exact::<Self>()?.get().value.bind(py).clone(),
        )?
        .unbind()
        .into_any()
        .pipe(Self::new)
        .into_py_any(py)
    }

    fn zip_with(&self, other: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if other.is_null() {
            return PyNull::get_any_ok(py);
        }
        f.call1((&self.value, &other.cast_exact::<Self>()?.get().value))?
            .unbind()
            .pipe(Self::new)
            .into_py_any(py)
    }

    fn reduce(&self, other: &Bound<'_, PyAny>, func: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let value = if other.is_null() {
            self.value.clone_ref(py)
        } else {
            let other_some = other.cast_exact::<Self>()?.get();
            func.call1((&self.value, &other_some.value))?.unbind()
        };
        Self::new(value).into_py_any(py)
    }

    fn xor(&self, optb: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = optb.py();
        if optb.is_null() {
            self.value.clone_ref(py).pipe(Self::new).into_py_any(py)
        } else {
            PyNull::get_any_ok(py)
        }
    }

    fn transpose(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let inner = self.value.bind(py);
        match inner.cast_exact::<PyoOk>().ok() {
            Some(ok_ref) => ok_ref
                .get()
                .value
                .clone_ref(py)
                .pipe(Self::new)
                .into_py_any(py)?
                .conv::<PyoOk>()
                .into_py_any(py),
            None => inner.cast_exact::<PyoErr>()?.clone().into_py_any(py),
        }
    }
    fn eq(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        match other.cast_exact::<Self>().ok() {
            Some(other_some) => self.value.bind(other.py()).eq(&other_some.get().value),
            None => Ok(false),
        }
    }

    fn ne(&self, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(!self.eq(other)?)
    }
    fn unwrap_or_none(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let value_repr = self.value.bind(py).repr()?;
        format!("Some({value_repr})").pipe(Ok)
    }
}
