use crate::{chunks::Chunks, inner::ListOf, prelude::*};
use derive_more::{AsMut, AsRef, Constructor, Deref, DerefMut};
use pyo3::prelude::*;
use pyo3_ext::{prelude::*, types::PyFrozenClass};

use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};
#[derive(Constructor, AsRef, AsMut, Deref, DerefMut)]
pub struct Collection<T, U> {
    #[deref]
    #[deref_mut]
    #[as_ref]
    #[as_mut]
    pub list: T,
    pub data: Py<U>,
}
impl<C: Chunks> AsRef<Self> for ListOf<C> {
    #[inline(always)]
    fn as_ref(&self) -> &Self {
        self
    }
}
impl<C: Chunks> AsMut<Self> for ListOf<C> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

pub trait ListGetter: PyFrozenClass + AsRef<RwLock<Self::T>> + Init {
    type C: Chunks;
    type T: AsRef<ListOf<Self::C>> + AsMut<ListOf<Self::C>> + PyRepr + Send + Sync;
    #[inline(always)]
    fn read(&self) -> RwLockReadGuard<'_, Self::T> {
        self.as_ref().try_read().unwrap()
    }
    #[inline(always)]
    fn write(&self) -> RwLockWriteGuard<'_, Self::T> {
        self.as_ref().try_write().unwrap()
    }
}
