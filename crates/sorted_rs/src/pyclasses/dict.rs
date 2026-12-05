use pyo3::{
    prelude::*,
    types::{PyDict, PyMapping},
};
use tap::prelude::*;

use crate::{pyclasses::CollectionLocked, types::Dict};

pub trait DictLocked: CollectionLocked<T = Dict<<Self as CollectionLocked>::C>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read()?.contains(value)
    }
    fn get_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.read()?.data.clone_ref(py).into_bound(py).pipe(Ok)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read()?.copy(py)?.conv::<Self>().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.read()?.get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.del_item(key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.set_item(key, value)
    }
    fn __copy__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.copy(py)
    }
    fn __ior__(&self, other: Bound<'_, PyAny>) -> PyResult<()> {
        self.update(Some(other), None)
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        self.read()?
            .or(value)?
            .conv::<Self>()
            .into_bound(value.py())
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        self.read()?.ror(value)?.conv::<Self>().into_bound(py)
    }
    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.write().map(|mut x| x.clear(py))
    }
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.write()?.pop(key, default)
    }
    fn popitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        self.write()?.popitem(py, index)
    }
    fn peekitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        self.read()?.peekitem(py, index)
    }
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.write()?.setdefault(key, default)
    }
    fn update(
        &self,
        m: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        self.write()?.update(m, kwargs)
    }
}
impl<T: CollectionLocked<T = Dict<<T as CollectionLocked>::C>>> DictLocked for T {}
