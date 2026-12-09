use crate::{
    ChunksByVal, Collection, IntoList, List, ListLocked,
    chunks::Chunks,
    pyclasses::{DictLocked, SetLocked},
    types::{Dict, Set},
};
use pyo3::{
    prelude::*,
    types::{PyDict, PySet},
};
use pyo3_ext::{args::BoundedEnum, prelude::NewEmpty};
use tap::prelude::*;
type NewCls<T> = PyResult<PyClassInitializer<T>>;
type Iterable<'py> = Option<&'py Bound<'py, PyAny>>;
type Kwargs<'py> = Option<Bound<'py, PyDict>>;
impl<C: Chunks> List<C> {
    pub fn try_new<T: ListLocked + From<Self>>(key: C::Func, iterable: Iterable<'_>) -> NewCls<T> {
        key.pipe(Self::new)
            .extend_with::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    fn into_collection<T: NewEmpty>(self, py: Python<'_>) -> Collection<C, T> {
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
            .extend_with(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    pub fn extend_with(mut self, iterable: Iterable<'_>) -> PyResult<Self> {
        if let Some(it) = iterable {
            it.try_iter()?.try_for_each(|value| self.add(value?))?;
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
            .extend_with(iterable, kwargs)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    #[inline(always)]
    fn extend_with(mut self, iterable: Iterable<'_>, kwargs: Kwargs<'_>) -> PyResult<Self> {
        self.update(iterable, kwargs)?;
        Ok(self)
    }
}
impl Dict<ChunksByVal> {
    pub fn from_keys<'py>(
        iterable: &Bound<'py, PyAny>,
        value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let py = iterable.py();
        let value = value.unwrap_or_else(|| py.None().into_bound(py));
        let it = iterable.try_iter()?.map(|key| Ok((key?, value.clone())));
        ().pipe(List::new)
            .into_collection::<PyDict>(py)
            .copy_from_iter(py, it)
    }
}
