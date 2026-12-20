use crate::{ChunksByKey, Collection, chunks::Chunks, item::KeyFunc, reprs::PyRepr};
use pyo3::prelude::*;
use pyo3_ext::{prelude::*, types::PyFrozenClass};
use std::borrow::Borrow;

pub trait CollectionLocked:
    PyFrozenClass + AsRef<Collection<Self::C, Self::T>> + From<Collection<Self::C, Self::T>> + Init
{
    type C: Chunks;
    type T: PyRepr;
    fn __len__(&self, py: Python<'_>) -> usize {
        self.as_ref().read(py).list.len()
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref().repr::<Self>(py)
    }
    fn bisect_left(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        let slf = self.as_ref();
        slf.read(value.py())
            .list
            .bisect_by_key::<true>(slf.func.call_on(value)?.borrow())
    }
    fn bisect_right(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        let slf = self.as_ref();
        slf.read(value.py())
            .list
            .bisect_by_key::<false>(slf.func.call_on(value)?.borrow())
    }
    fn index(
        &self,
        value: Bound<'_, PyAny>,
        start: Option<isize>,
        stop: Option<isize>,
    ) -> PyResult<usize> {
        let slf = self.as_ref();
        slf.read(value.py())
            .list
            .index(slf.func.call_on(&value)?.borrow(), &value, (start, stop))
    }
    fn reset(&self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        self.as_ref().write(load.py()).list.reset(load)
    }
    fn bisect_key_left(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.as_ref().read(key.py()).list.bisect_by_key::<true>(key)
    }
    fn bisect_key_right(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.as_ref()
            .read(key.py())
            .list
            .bisect_by_key::<false>(key)
    }
}
