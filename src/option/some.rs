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
    type Obj = PyResult<Py<PyAny>>;
    type Pred = PyResult<bool>;
    type Value = Py<PyAny>;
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
    fn expect(&self, msg: &Bound<'_, PyAny>) -> Self::Value {
        self.value.clone_ref(msg.py())
    }
    fn is_some(&self) -> bool {
        true
    }

    fn is_none(&self) -> bool {
        false
    }

    fn unwrap(&self, py: Python<'_>) -> Self::Value {
        self.value.clone_ref(py)
    }
    fn unwrap_or_else(&self, f: &Bound<'_, PyAny>) -> Self::Value {
        self.value.clone_ref(f.py())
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

    fn is_some_and(
        &self,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred {
        predicate
            .call_concat((self.value.bind(predicate.py()), args), kwargs)?
            .is_truthy()
    }

    fn is_none_or(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Pred {
        func.call_concat((self.value.bind(func.py()), args), kwargs)?
            .is_truthy()
    }

    fn map(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        let py = func.py();
        func.call_concat((self.value.bind(py), args), kwargs)?
            .unbind()
            .pipe(Self::new)
            .into_py_any(py)
    }
    fn and_(&self, optb: &Bound<'_, PyAny>) -> Py<PyAny> {
        optb.to_owned().unbind()
    }

    fn and_then(
        &self,
        func: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        func.call_concat((self.value.bind(func.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    fn map_or(
        &self,
        default: &Bound<'_, PyAny>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        f.call_concat((self.value.bind(default.py()), args), kwargs)?
            .unbind()
            .pipe(Ok)
    }

    #[allow(unused_variables)]
    fn map_or_else(&self, default: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        f.call1((&self.value,))?.unbind().pipe(Ok)
    }

    fn filter(
        slf: &Bound<'_, Self>,
        predicate: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        let py = predicate.py();
        if predicate
            .call_concat((slf.get().value.bind(py), args), kwargs)?
            .is_truthy()?
        {
            slf.to_owned().into_any().unbind().pipe(Ok)
        } else {
            PyNull::get_any_ok(py)
        }
    }

    fn flatten(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }

    fn inspect(
        slf: Bound<'_, Self>,
        f: &Bound<'_, PyAny>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self::Obj {
        f.call_concat((slf.get().value.bind(f.py()), args), kwargs)?;
        slf.into_any().unbind().pipe(Ok)
    }

    fn map_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj {
        let py = func.py();

        Self::new(func.call1(self.value.bind(py).cast::<PyTuple>()?)?.unbind()).into_py_any(py)
    }
    fn and_then_star(&self, func: &Bound<'_, PyAny>) -> Self::Obj {
        func.call1(self.value.bind(func.py()).cast::<PyTuple>()?)?
            .unbind()
            .pipe(Ok)
    }

    fn zip(&self, other: &Bound<'_, PyAny>) -> Self::Obj {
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

    fn zip_with(&self, other: &Bound<'_, PyAny>, f: &Bound<'_, PyAny>) -> Self::Obj {
        let py = other.py();
        if other.is_null() {
            return PyNull::get_any_ok(py);
        }
        f.call1((&self.value, &other.cast_exact::<Self>()?.get().value))?
            .unbind()
            .pipe(Self::new)
            .into_py_any(py)
    }

    fn reduce(
        slf: &Bound<'_, Self>,
        other: &Bound<'_, PyAny>,
        func: &Bound<'_, PyAny>,
    ) -> Self::Obj {
        if other.is_null() {
            slf.to_owned().into_any().unbind().pipe(Ok)
        } else {
            let other_some = other.cast_exact::<Self>()?.get();
            func.call1((&slf.get().value, &other_some.value))?
                .unbind()
                .pipe(Self::new)
                .into_py_any(other.py())
        }
    }

    fn xor(slf: &Bound<'_, Self>, optb: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if optb.is_null() {
            slf.to_owned().into_any().unbind().pipe(Ok)
        } else {
            PyNull::get_any_ok(optb.py())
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
    fn eq(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred {
        match other.cast_exact::<Self>().ok() {
            Some(other_some) => slf.get().value.bind(other.py()).eq(&other_some.get().value),
            None => Ok(false),
        }
    }

    fn ne(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> Self::Pred {
        Ok(!Self::eq(slf, other)?)
    }
    fn unwrap_or_none(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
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

    #[allow(unused_variables)]
    #[pyo3(signature = (optb, /))]
    fn or_<'py>(slf: Bound<'py, Self>, optb: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    #[allow(unused_variables)]
    #[pyo3(signature = (f, /))]
    fn or_else<'py>(slf: Bound<'py, Self>, f: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    #[pyo3(signature = (err, /))]
    fn ok_or(&self, err: &Bound<'_, PyAny>) -> PyoOk {
        self.value.clone_ref(err.py()).into()
    }

    #[pyo3(signature = (err, /))]
    fn ok_or_else(&self, err: &Bound<'_, PyAny>) -> PyoOk {
        self.value.clone_ref(err.py()).into()
    }

    fn unzip(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (a, b) = self.value.bind(py).extract::<(Py<PyAny>, Py<PyAny>)>()?;
        Ok((Self::new(a).into_py_any(py)?, Self::new(b).into_py_any(py)?))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let value_repr = self.value.bind(py).repr()?;
        format!("Some({value_repr})").pipe(Ok)
    }
}
