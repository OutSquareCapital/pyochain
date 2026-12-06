use std::ptr;

use crate::{
    chunks::{Chunks, ChunksByVal},
    iter::{Iter, cursor::CursorMethods},
    lengths::Lengths,
    pyclasses::CollectionLocked,
};
use derive_more::Constructor;
use pyo3::prelude::*;
use tap::Pipe;
/// Wrapper type to hold pointers to the inner data of a sorted collection.
/// Allow fast iteration without `RwLock` overhead.\
/// This is (as of now) the only way to even COMPETE with sortedcontainers iterator.
#[derive(Debug, Constructor)]
pub(super) struct InnerRef {
    /// Pointer to the values of the sorted collection.
    values: *const ChunksByVal,
    /// Pointer to the lengths index of the sorted collection, whose root is its length.
    lengths: *const Lengths,
    /// Keeps the collection alive so `values` and `len` stay valid.
    owner: Py<PyAny>,
}
impl InnerRef {
    pub fn clone_ref(&self, py: Python<'_>) -> Self {
        Self::new(self.values, self.lengths, self.owner.clone_ref(py))
    }
    pub fn from_owner<T: CollectionLocked>(value: &Bound<'_, T>, pyref: &T) -> PyResult<Self> {
        let owner = value.clone().into_any().unbind();
        let guard = pyref.read()?;
        let list = guard.as_ref();
        Self::new(
            ptr::from_ref(list.chunks.values()),
            ptr::from_ref(&list.lengths),
            owner,
        )
        .pipe(Ok)
    }
    #[inline(always)]
    pub fn values(&self) -> &ChunksByVal {
        unsafe { &*self.values }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        unsafe { (*self.lengths).len() }
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    pub fn into_iterator<const FWD: bool, T: CursorMethods>(self, cursor: T) -> Iter<FWD, T> {
        Iter::new(self, cursor)
    }
}
unsafe impl Send for InnerRef {}
unsafe impl Sync for InnerRef {}
