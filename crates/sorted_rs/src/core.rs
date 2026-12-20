use derive_more::Constructor;
use derive_new::new;
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use pyo3::{PyTypeInfo, prelude::*, sync::RwLockExt};

use crate::{
    RawList,
    chunks::Chunks,
    item::KeyFunc,
    reprs::PyRepr,
    table::{PyHashTable, TableValue},
};

#[derive(new)]
pub struct Collection<T: Chunks, U> {
    pub(crate) func: T::Func,
    #[new(into)]
    pub(crate) inner: RwLock<Inner<T, U>>,
}
#[derive(Constructor)]
pub struct Inner<T: Chunks, U> {
    pub list: RawList<T>,
    pub data: U,
}
impl<T: Chunks, U: PyRepr> Collection<T, U> {
    /// Waits, detached from the interpreter, while another thread writes.\
    /// Recursive: never queues behind a waiting writer, so a read nested in another read of the same thread can't deadlock.
    #[inline(always)]
    pub fn read(&self, py: Python<'_>) -> RwLockReadGuard<'_, Inner<T, U>> {
        let lock = &self.inner;
        lock.try_read_recursive()
            .unwrap_or_else(|| py.detach(|| lock.read_recursive()))
    }
    /// Waits, detached from the interpreter, while another thread reads or writes.
    #[inline(always)]
    pub fn write(&self, py: Python<'_>) -> RwLockWriteGuard<'_, Inner<T, U>> {
        self.inner.write_py_attached(py)
    }
    pub fn repr<R: PyTypeInfo>(&self, py: Python<'_>) -> PyResult<String> {
        let name = R::type_object(py).name()?;
        let inner = self.read(py);
        let values = U::items_repr(&inner, py)?;
        match self.func.key_repr(py) {
            Ok(Some(key)) => Ok(format!("{name}({key}, {values})")),
            Ok(None) => Ok(format!("{name}({values})")),
            Err(e) => Err(e),
        }
    }
}
impl<T: Chunks, V: TableValue> Inner<T, PyHashTable<V>> {
    pub(crate) fn empty() -> Self {
        Self::new(RawList::new(), PyHashTable::new())
    }
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        Self::new(self.list.clone_ref(py), self.data.clone_ref(py))
    }
    pub(crate) fn clear(&mut self) {
        self.list.clear();
        self.data.clear();
    }
}
