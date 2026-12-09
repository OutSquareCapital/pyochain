use crate::{
    ChunksByKey, ChunksByVal, IntoList, List, ListLocked,
    chunks::Chunks,
    pyclasses::{DictLocked, SetLocked},
    types::{Dict, ListOfKeys, ListOfVals, Set},
};
use pyo3::{
    prelude::*,
    types::{PyDict, PySet},
};
use pyo3_ext::args::BoundedEnum;
use tap::prelude::*;
type NewCls<T> = PyResult<PyClassInitializer<T>>;

impl ListOfVals {
    #[inline]
    pub fn try_new<T>(iterable: Option<&Bound<'_, PyAny>>) -> NewCls<T>
    where
        T: ListLocked + From<Self>,
    {
        let py = iterable.py();
        let mut out = Self::default();
        if let Some(data) = iterable {
            IntoList::try_new::<T>(data)?.extend_into(py, &mut out)?;
        }
        out.conv::<T>().init().pipe(Ok)
    }
}
impl ListOfKeys {
    #[inline]
    pub fn try_new<T>(key: Bound<'_, PyAny>, iterable: Option<&Bound<'_, PyAny>>) -> NewCls<T>
    where
        T: ListLocked + From<Self>,
    {
        let py = key.py();
        let mut slf = key.unbind().pipe(ChunksByKey::new).pipe(Self::new);
        if let Some(data) = iterable {
            IntoList::try_new::<T>(data)?.extend_into(py, &mut slf)?;
        }
        slf.conv::<T>().init().pipe(Ok)
    }
}
impl Set<ChunksByVal> {
    pub fn try_new<T: SetLocked + From<Self>>(iterable: Option<Bound<'_, PyAny>>) -> NewCls<T> {
        Self::build(List::default(), iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}
impl Set<ChunksByKey> {
    pub fn try_new<T: SetLocked + From<Self>>(
        key: Bound<'_, PyAny>,
        iterable: Option<Bound<'_, PyAny>>,
    ) -> NewCls<T> {
        key.unbind()
            .pipe(ChunksByKey::new)
            .pipe(List::new)
            .pipe(|list| Self::build(list, iterable))?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}
impl Dict<ChunksByVal> {
    pub fn try_new<T: DictLocked + From<Self>>(
        iterable: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> NewCls<T> {
        let mut dict = Self::empty(iterable.py());
        dict.update(iterable, kwargs)?;
        dict.conv::<T>().init().pipe(Ok)
    }
}
impl Dict<ChunksByKey> {
    pub fn try_new<T: DictLocked + From<Self>>(
        key: Bound<'_, PyAny>,
        iterable: Option<Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> NewCls<T> {
        let py = key.py();
        let mut dict = key
            .unbind()
            .pipe(ChunksByKey::new)
            .pipe(ListOfKeys::new)
            .pipe(|list| Self::new(list, PyDict::new(py).unbind()));
        dict.update(iterable, kwargs)?;
        dict.conv::<T>().init().pipe(Ok)
    }
}

impl TryFrom<Bound<'_, PyAny>> for Set<ChunksByVal> {
    type Error = PyErr;
    fn try_from(iterable: Bound<'_, PyAny>) -> PyResult<Self> {
        Self::build(List::default(), Some(iterable))
    }
}
impl<C: Chunks> Set<C> {
    #[inline(always)]
    fn build(list: List<C>, iterable: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut slf = Self::new(list, PySet::new_empty(iterable.py()));
        if let Some(it) = iterable {
            it.try_iter()?.try_for_each(|value| slf.add(value?))?;
        }
        Ok(slf)
    }
}
impl<C: Chunks> List<C> {
    #[inline(always)]
    fn build<T: ListLocked>(mut self, iterable: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if let Some(data) = iterable {
            IntoList::try_new::<T>(data)?.extend_into(iterable.py(), &mut self)?;
        }
        Ok(self)
    }
}
