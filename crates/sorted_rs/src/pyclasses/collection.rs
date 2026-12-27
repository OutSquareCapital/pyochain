use crate::{ChunksByKey, chunks::Chunks, item::KeyFunc, list::List, prelude::*};
use pyo3::{
    prelude::*,
    sync::RwLockExt,
    types::{PyTuple, PyType},
};
use pyo3_ext::{prelude::*, types::PyFrozenClass};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
pub trait CollectionLocked: PyFrozenClass + AsRef<RwLock<Self::T>> + From<Self::T> + Init {
    type C: Chunks;
    type T: AsMut<List<Self::C>> + PyRepr<Self::C> + Send + Sync;
    /// Waits, detached from the interpreter, while another thread writes.\
    /// Recursive: never queues behind a waiting writer, so a read nested in another read of the same thread can't deadlock.
    #[inline(always)]
    fn read(&self, py: Python<'_>) -> RwLockReadGuard<'_, Self::T> {
        let lock = self.as_ref();
        lock.try_read_recursive()
            .unwrap_or_else(|| py.detach(|| lock.read_recursive()))
    }
    /// Waits, detached from the interpreter, while another thread reads or writes.
    #[inline(always)]
    fn write(&self, py: Python<'_>) -> RwLockWriteGuard<'_, Self::T> {
        self.as_ref().write_py_attached(py)
    }
    fn __len__(&self, py: Python<'_>) -> usize {
        self.read(py).as_ref().len()
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.read(py).repr::<Self>(py)
    }
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyType>, Bound<'py, PyTuple>)> {
        let slf = self.read(py);
        slf.items(py)
            .and_then(|items| slf.as_ref().func.init_args(items))
            .map(|args| (Self::type_object(py), args))
    }
    fn bisect_left(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.read(value.py()).as_ref().bisect::<true>(value)
    }
    fn bisect_right(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.read(value.py()).as_ref().bisect::<false>(value)
    }
    fn index(
        &self,
        value: Bound<'_, PyAny>,
        start: Option<isize>,
        stop: Option<isize>,
    ) -> PyResult<usize> {
        self.read(value.py()).as_ref().index(&value, (start, stop))
    }
    fn reset(&self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        self.write(load.py()).as_mut().reset(load)
    }
    fn bisect_key_left(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.read(key.py()).as_ref().bisect_by_key::<true>(key)
    }
    fn bisect_key_right(&self, key: &Bound<'_, PyAny>) -> PyResult<usize>
    where
        Self: CollectionLocked<C = ChunksByKey>,
    {
        self.read(key.py()).as_ref().bisect_by_key::<false>(key)
    }
}
