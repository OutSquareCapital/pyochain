use crate::{
    Collection, IntoList, List, ListLocked, SetOp,
    chunks::Chunks,
    extend::{IntoDict, IntoSet},
    pyclasses::{DictLocked, SetLocked},
    types::{Dict, Set},
};
use pyo3::{
    prelude::*,
    types::{PyDict, PySet},
};
use pyo3_ext::prelude::*;
use tap::prelude::*;
type NewCls<T> = PyResult<PyClassInitializer<T>>;
type Iterable<'py> = Option<&'py Bound<'py, PyAny>>;
type Kwargs<'py> = Option<&'py Bound<'py, PyDict>>;
impl<C: Chunks> List<C> {
    pub fn try_new<T: ListLocked + From<Self>>(key: C::Func, iterable: Iterable<'_>) -> NewCls<T> {
        key.pipe(Self::new)
            .extend_with::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    pub(crate) fn into_collection<T: NewEmpty>(self, py: Python<'_>) -> Collection<C, T> {
        Collection::new(self, T::new_empty(py))
    }
    #[inline(always)]
    fn extend_with<T: ListLocked>(mut self, iterable: Iterable<'_>) -> PyResult<Self> {
        if let Some(data) = iterable {
            IntoList::try_new::<T>(data)?.extend_into(iterable.py(), &mut self)?;
        }
        Ok(self)
    }
}
impl<C: Chunks> Set<C> {
    pub fn try_new<T: SetLocked + From<Self>>(key: C::Func, iterable: Iterable<'_>) -> NewCls<T> {
        key.pipe(List::<C>::new)
            .into_collection::<PySet>(iterable.py())
            .extend_with::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    pub fn extend_with<T: SetLocked>(mut self, iterable: Iterable<'_>) -> PyResult<Self> {
        if let Some(it) = iterable {
            IntoSet::new::<T>(it.clone())?.op_mut(&mut self, SetOp::Union)?;
        }
        Ok(self)
    }
}
impl<C: Chunks> Dict<C> {
    pub fn try_new<T>(key: C::Func, iterable: Iterable<'_>, kwargs: Kwargs<'_>) -> NewCls<T>
    where
        T: DictLocked + From<Self>,
    {
        let py = iterable.py();
        key.pipe(List::<C>::new)
            .into_collection::<PyDict>(py)
            .extend_with::<T>(iterable, kwargs)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    fn extend_with<T: DictLocked>(
        mut self,
        iterable: Iterable<'_>,
        kwargs: Kwargs<'_>,
    ) -> PyResult<Self> {
        IntoDict::try_new::<T>(iterable, kwargs)?.extend_into(&mut self)?;
        Ok(self)
    }
}
