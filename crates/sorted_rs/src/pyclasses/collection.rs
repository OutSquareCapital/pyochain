use crate::{ChunksByKey, chunks::Chunks, errors, list::List, prelude::*};
use pyo3::prelude::*;
use pyo3_ext::{prelude::*, types::PyFrozenClass};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
pub trait CollectionLocked: PyFrozenClass + AsRef<RwLock<Self::T>> + From<Self::T> + Init {
    type C: Chunks;
    type T: AsRef<List<Self::C>> + AsMut<List<Self::C>> + PyRepr + Send + Sync;
    #[inline(always)]
    fn read(&self) -> PyResult<RwLockReadGuard<'_, Self::T>> {
        self.as_ref().try_read().ok_or_else(errors::reentrant_call)
    }
    #[inline(always)]
    fn write(&self) -> PyResult<RwLockWriteGuard<'_, Self::T>> {
        self.as_ref().try_write().ok_or_else(errors::reentrant_call)
    }
    fn __len__(&self) -> PyResult<usize> {
        self.read().map(|x| x.as_ref().len())
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.read()?.repr::<Self>(py)
    }
    fn bisect_left(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.read()?.as_ref().bisect::<true>(value)
    }
    fn bisect_right(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.read()?.as_ref().bisect::<false>(value)
    }
    fn index(
        &self,
        value: Bound<'_, PyAny>,
        start: Option<isize>,
        stop: Option<isize>,
    ) -> PyResult<usize> {
        self.read()?.as_ref().index(&value, (start, stop))
    }
    fn reset(&self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write()?.as_mut().reset(load)
    }
    fn bisect_key_left(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.read()?.as_ref().bisect_by_key::<true>(key)
    }
    fn bisect_key_right(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.read()?.as_ref().bisect_by_key::<false>(key)
    }
}
