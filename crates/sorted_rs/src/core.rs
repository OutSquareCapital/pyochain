use derive_new::new;
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use pyo3::{PyTypeInfo, prelude::*, sync::RwLockExt};

use crate::{RawList, chunks::Chunks, item::KeyFunc, reprs::PyRepr};

#[derive(new)]
pub struct Collection<T: Chunks, U> {
    pub(crate) func: T::Func,
    #[new(into)]
    pub list: RwLock<RawList<T>>,
    pub data: U,
}
impl<T: Chunks, U: PyRepr> Collection<T, U> {
    /// Waits, detached from the interpreter, while another thread writes.\
    /// Recursive: never queues behind a waiting writer, so a read nested in another read of the same thread can't deadlock.
    #[inline(always)]
    pub fn read(&self, py: Python<'_>) -> RwLockReadGuard<'_, RawList<T>> {
        let lock = &self.list;
        lock.try_read_recursive()
            .unwrap_or_else(|| py.detach(|| lock.read_recursive()))
    }
    /// Waits, detached from the interpreter, while another thread reads or writes.
    #[inline(always)]
    pub fn write(&self, py: Python<'_>) -> RwLockWriteGuard<'_, RawList<T>> {
        self.list.write_py_attached(py)
    }
    pub fn repr<R: PyTypeInfo>(&self, py: Python<'_>) -> PyResult<String> {
        let name = R::type_object(py).name()?;
        let values = U::items_repr(self, py)?;
        match self.func.key_repr(py) {
            Ok(Some(key)) => Ok(format!("{name}({key}, {values})")),
            Ok(None) => Ok(format!("{name}({values})")),
            Err(e) => Err(e),
        }
    }
}
