use pyo3::{
    prelude::*,
    types::{PyDict, PyMapping},
};
use pyo3_ext::prelude::*;
use tap::prelude::*;

use crate::{pyclasses::CollectionLocked, types::Dict};

pub trait DictLocked: CollectionLocked<T = Dict<<Self as CollectionLocked>::C>> {
    fn __contains__(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.read(value.py()).contains(value)
    }
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, Self>> {
        self.read(py).copy(py)?.conv::<Self>().init().into_bound(py)
    }
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.read(key.py()).get_item(key)
    }
    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write(key.py()).del_item(key)
    }
    fn __setitem__(&self, key: Bound<'_, PyAny>, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.write(key.py()).set_item(key, value)
    }
    fn __or__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        self.read(py)
            .or(value)?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn __ror__<'py>(&self, value: &Bound<'py, PyMapping>) -> PyResult<Bound<'py, Self>> {
        let py = value.py();
        self.read(py)
            .ror(value)?
            .conv::<Self>()
            .init()
            .into_bound(py)
    }
    fn clear(&self, py: Python<'_>) {
        self.write(py).clear(py);
    }
    fn pop<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.write(key.py()).pop(key, default)
    }
    fn popitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        self.write(py).popitem(py, index)
    }
    fn peekitem<'py>(
        &self,
        py: Python<'py>,
        index: isize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        self.read(py).peekitem(py, index)
    }
    fn setdefault<'py>(
        &self,
        key: Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.write(key.py()).setdefault(key, default)
    }
    fn update(
        &self,
        m: Option<&Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        self.write(m.py()).update(m, kwargs)
    }
}
impl<T: CollectionLocked<T = Dict<<T as CollectionLocked>::C>>> DictLocked for T {}
