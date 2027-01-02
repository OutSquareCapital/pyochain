use crate::{
    abc::{self, traits::ImplPyoReversible},
    collections, iterators,
    traits::{IntoWrapper, PyWrapper},
};
use derive_more::{AsRef, From};
use either::Either;
use pyo3::{
    exceptions::PyKeyError,
    intern,
    prelude::*,
    types::{PyDict, PyIterator, PyNotImplemented, PyTuple, PyType},
};
use pyo3_ext::{args::Sentinel, prelude::*, pylibs, types::PyCmpOut};
use pyochain_macros::{py_abc, try_cast};
use tap::prelude::*;

#[py_abc(Dict, collections::PyoCounter)]
trait DictPop: AsRef<Py<PyDict>> {
    #[pyo3(signature = (key, default = Sentinel::default(), /))]
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Sentinel<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        self.as_ref()
            .bind(py)
            .try_pop(key)?
            .or_else(|| Option::from(default))
            .ok_or_else(|| PyKeyError::missing(key))
    }
}

#[derive(From, AsRef)]
#[pyclass(module = "pyochain.builtins",frozen, generic, extends=abc::PyoMutableMapping)]
pub struct Dict(Py<PyDict>);
#[pymethods]
impl Dict {
    #[allow(unused_variables)]
    #[classmethod]
    #[pyo3(signature = (keys, value=None))]
    fn from_keys<'py>(
        cls: &Bound<'py, PyType>,
        keys: &Bound<'py, PyAny>,
        value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, Self>> {
        value
            .map_or_else(
                || PyDict::from_keys(keys),
                |v| PyDict::from_keys_with_default(keys, v),
            )
            .and_then(Bound::into_wrapper)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref().bind(py).as_any().pipe(Self::get_repr)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> Bound<'py, PyIterator> {
        self.as_ref().bind(py).iter_py()
    }

    fn __contains__(&self, key: Bound<'_, PyAny>) -> PyResult<bool> {
        self.as_ref().bind(key.py()).contains(key)
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().bind(py).len()
    }

    fn __getitem__<'py>(&self, key: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.as_ref().bind(key.py()).as_any().get_item(key)
    }

    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(key.py()).set_item(key, value)
    }

    fn __delitem__(&self, key: Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().bind(key.py()).del_item(key)
    }

    fn __eq__<'py>(&self, other: &Bound<'py, PyAny>) -> PyCmpOut<'py, bool> {
        let py = other.py();
        let inner = self.as_ref().bind(py);
        try_cast! {
            match other {
                Case::PyDict(dict) => inner.eq(dict).map(Either::Left),
                CaseExact::Dict(dict) => inner.eq(dict.get().as_ref().bind(py)).map(Either::Left),
                _ => PyNotImplemented::from_cmp(py),
            }
        }
    }

    fn __or__<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        self.union(value)
    }

    fn __ror__<'py>(&self, value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        Self::extract_union(value)
            .and_then(|r| r.bitor(self.as_ref().bind(py)))
            .and_then(|new| unsafe { new.cast_into_unchecked::<PyDict>() }.into_wrapper())
    }

    fn __ior__<'py>(slf: Bound<'py, Self>, value: &Bound<'py, PyAny>) -> PyResult<()> {
        Self::union_mut(slf, value)?;
        Ok(())
    }

    #[staticmethod]
    fn from_object<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        obj.getattr(intern!(obj.py(), "__dict__"))
            .and_then(|x| unsafe { x.cast_into_unchecked::<PyDict>() }.into_wrapper())
    }

    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.as_ref().bind(py).copy().and_then(Bound::into_wrapper)
    }

    fn union<'py>(&self, other: &Bound<'py, PyAny>) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let rhs = Self::extract_union(other)?;
        self.as_ref()
            .bind(py)
            .bitor(rhs)
            .and_then(|new| unsafe { new.cast_into_unchecked::<PyDict>() }.into_wrapper())
    }

    fn union_mut<'py>(
        slf: Bound<'py, Self>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, Self>> {
        let py = other.py();
        let lhs = slf.get().as_ref().bind(py);
        other
            .cast_exact::<Self>()
            .map_or_else(
                |_| lhs.ior(other),
                |x| lhs.ior(x.get().as_ref().bind(py).as_any()),
            )
            .map(|_| slf)
    }

    fn popitem<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        self.as_ref().bind(py).popitem()
    }

    fn clear(&self, py: Python<'_>) {
        self.as_ref().bind(py).clear();
    }
    #[pyo3(signature = (m=None, /, **kwargs))]
    fn update(
        &self,
        m: Option<Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        match (m, kwargs) {
            (None, None) => Ok(()),
            (None, Some(kwargs)) => self.as_ref().bind(kwargs.py()).update(kwargs.as_mapping()),
            (Some(m), _) => self
                .as_ref()
                .bind(m.py())
                .call_method(intern!(m.py(), "update"), (m,), kwargs)
                .map(|_| ()),
        }
    }
    #[pyo3(signature = (key, default=None, /))]
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = key.py();
        self.as_ref()
            .bind(py)
            .call_method1(intern!(py, "setdefault"), (key, default))
    }
}
impl ImplPyoReversible for Dict {
    fn rev<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, iterators::Iter>> {
        self.as_ref()
            .bind(py)
            .as_any()
            .pipe(pylibs::builtins::reversed)
            .into_wrapper()
    }
}
