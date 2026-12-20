use crate::{
    ListLocked, RawList, SetOp,
    chunks::Chunks,
    core::Inner,
    extend::IntoList,
    extend::{IntoDict, IntoSet},
    pyclasses::{DictLocked, SetLocked},
    types::{Dict, List, Set},
};
use pyo3::{prelude::*, types::PyDict};
use pyo3_ext::prelude::*;
use tap::prelude::*;
type NewCls<T> = PyResult<PyClassInitializer<T>>;
type Iterable<'py> = Option<&'py Bound<'py, PyAny>>;
type Kwargs<'py> = Option<&'py Bound<'py, PyDict>>;
impl<C: Chunks> List<C> {
    pub fn try_new<T: ListLocked<C = C>>(key: C::Func, iterable: Iterable<'_>) -> NewCls<T> {
        Self::new(key, Inner::new(RawList::new(), ()))
            .extend_with::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    fn extend_with<T: ListLocked<C = C>>(mut self, iterable: Iterable<'_>) -> PyResult<Self> {
        if let Some(data) = iterable {
            IntoList::try_new::<T>(data, &self.func)?
                .extend_into(data.py(), &mut self.inner.get_mut().list)?;
        }
        Ok(self)
    }
}
impl<C: Chunks> Set<C> {
    pub fn try_new<T: SetLocked<C = C>>(key: C::Func, iterable: Iterable<'_>) -> NewCls<T> {
        Self::new(key, Inner::empty())
            .extend_with::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    pub fn extend_with<T: SetLocked<C = C>>(self, iterable: Iterable<'_>) -> PyResult<Self> {
        if let Some(it) = iterable {
            IntoSet::new::<T>(it)?.op_mut(it.py(), &self, SetOp::Union)?;
        }
        Ok(self)
    }
}
impl<C: Chunks> Dict<C> {
    pub fn try_new<T>(key: C::Func, iterable: Iterable<'_>, kwargs: Kwargs<'_>) -> NewCls<T>
    where
        T: DictLocked + From<Self>,
    {
        Self::new(key, Inner::empty())
            .extend_with::<T>(iterable, kwargs)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    fn extend_with<T: DictLocked>(
        self,
        iterable: Iterable<'_>,
        kwargs: Kwargs<'_>,
    ) -> PyResult<Self> {
        IntoDict::try_new::<T>(iterable, kwargs)?.extend_into(iterable.py(), &self)?;
        Ok(self)
    }
}
