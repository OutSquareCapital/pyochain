use std::ptr;

use crate::{
    chunks::{Chunks, ChunksByVal},
    iter::{Iter, cursor::CursorMethods},
    lengths::Lengths,
    pyclasses::CollectionLocked,
};
use derive_more::Constructor;
use parking_lot::RwLock;
#[cfg(Py_GIL_DISABLED)]
use parking_lot::lock_api::{RawRwLock, RawRwLockRecursive};
use pyo3::prelude::*;
#[cfg(Py_GIL_DISABLED)]
use pyo3_ext::prelude::assume_attached;
/// Wrapper type to hold pointers to the inner data of a sorted collection.
/// Allow fast iteration without `RwLock` overhead.\
/// This is (as of now) the only way to even COMPETE with sortedcontainers iterator.
#[derive(Debug, Constructor)]
pub(super) struct InnerRef {
    /// Pointer to the values of the sorted collection.
    values: *const ChunksByVal,
    /// Pointer to the lengths index of the sorted collection, whose root is its length.
    lengths: *const Lengths,
    lock: RawLock,
    /// Keeps the collection alive so `values` and `len` stay valid.
    owner: Py<PyAny>,
}
impl InnerRef {
    pub fn clone_ref(&self, py: Python<'_>) -> Self {
        Self::new(
            self.values,
            self.lengths,
            self.lock,
            self.owner.clone_ref(py),
        )
    }
    pub fn from_owner<T: CollectionLocked>(value: &Bound<'_, T>, pyref: &T) -> Self {
        let owner = value.clone().into_any().unbind();
        let collection = pyref.as_ref();
        let guard = collection.read(value.py());
        Self::new(
            ptr::from_ref(guard.list.chunks.values()),
            ptr::from_ref(&guard.list.lengths),
            (&collection.inner).into(),
            owner,
        )
    }
    /// Runs `f` with the collection read-locked.
    #[inline(always)]
    pub fn locked<R>(&self, f: impl FnOnce() -> R) -> R {
        self.lock.locked(f)
    }
    /// The values of the collection: only valid inside [`Self::locked`].
    #[inline(always)]
    pub fn values(&self) -> &ChunksByVal {
        unsafe { &*self.values }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.locked(|| unsafe { (*self.lengths).len() })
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

/// The lock of the iterated collection.\
/// On the free-threaded build, each access to the data takes it in read, like `CPython`'s set iterator.\
/// With the GIL, writes can't run concurrently with an access, so it's a no-op.
#[cfg(Py_GIL_DISABLED)]
#[derive(Debug, Clone, Copy)]
struct RawLock(*const parking_lot::RawRwLock);
#[cfg(Py_GIL_DISABLED)]
impl RawLock {
    #[inline(always)]
    fn locked<R>(self, f: impl FnOnce() -> R) -> R {
        let raw = unsafe { &*self.0 };
        if !raw.try_lock_shared_recursive() {
            unsafe { assume_attached() }.detach(|| raw.lock_shared_recursive());
        }
        let out = f();
        unsafe { raw.unlock_shared() };
        out
    }
}
#[cfg(Py_GIL_DISABLED)]
impl<T> From<&RwLock<T>> for RawLock {
    fn from(lock: &RwLock<T>) -> Self {
        Self(ptr::from_ref(unsafe { lock.raw() }))
    }
}

#[cfg(not(Py_GIL_DISABLED))]
#[derive(Debug, Clone, Copy)]
struct RawLock;
#[cfg(not(Py_GIL_DISABLED))]
impl RawLock {
    #[allow(clippy::unused_self)]
    #[inline(always)]
    fn locked<R>(self, f: impl FnOnce() -> R) -> R {
        f()
    }
}
#[cfg(not(Py_GIL_DISABLED))]
impl<T> From<&RwLock<T>> for RawLock {
    fn from(_: &RwLock<T>) -> Self {
        Self
    }
}
