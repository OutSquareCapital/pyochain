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
use pyo3_ext::{args::BoundedEnum, prelude::NewEmpty};
use tap::prelude::*;
type NewCls<T> = PyResult<PyClassInitializer<T>>;

impl ListOfVals {
    #[inline]
    pub fn try_new<T>(iterable: Option<&Bound<'_, PyAny>>) -> NewCls<T>
    where
        T: ListLocked + From<Self>,
    {
        Self::default()
            .build::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}
impl ListOfKeys {
    #[inline]
    pub fn try_new<T>(key: Bound<'_, PyAny>, iterable: Option<&Bound<'_, PyAny>>) -> NewCls<T>
    where
        T: ListLocked + From<Self>,
    {
        key.unbind()
            .pipe(ChunksByKey::new)
            .pipe(Self::new)
            .build::<T>(iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}
impl Set<ChunksByVal> {
    pub fn try_new<T: SetLocked + From<Self>>(iterable: Option<&Bound<'_, PyAny>>) -> NewCls<T> {
        Self::build(List::default(), iterable)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}
impl Set<ChunksByKey> {
    pub fn try_new<T: SetLocked + From<Self>>(
        key: Bound<'_, PyAny>,
        iterable: Option<&Bound<'_, PyAny>>,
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
        iterable: Option<&Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> NewCls<T> {
        let py = iterable.py();
        Self::new(List::default(), PyDict::new_empty(py))
            .build(iterable, kwargs)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
    pub fn from_keys<'py>(
        iterable: &Bound<'py, PyAny>,
        value: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let py = iterable.py();
        let value = value.unwrap_or_else(|| py.None().into_bound(py));
        iterable
            .try_iter()?
            .map(|key| Ok((key?, value.clone())))
            .pipe(|v| Self::new(List::default(), PyDict::new_empty(py)).copy_from_iter(py, v))
    }
}
impl Dict<ChunksByKey> {
    pub fn try_new<T: DictLocked + From<Self>>(
        key: Bound<'_, PyAny>,
        iterable: Option<&Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> NewCls<T> {
        let py = key.py();
        key.unbind()
            .pipe(ChunksByKey::new)
            .pipe(ListOfKeys::new)
            .pipe(|list| Self::new(list, PyDict::new_empty(py)))
            .build(iterable, kwargs)?
            .conv::<T>()
            .init()
            .pipe(Ok)
    }
}

impl TryFrom<&Bound<'_, PyAny>> for Set<ChunksByVal> {
    type Error = PyErr;
    fn try_from(iterable: &Bound<'_, PyAny>) -> PyResult<Self> {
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
impl<C: Chunks> Dict<C> {
    #[inline(always)]
    fn build(
        mut self,
        iterable: Option<&Bound<'_, PyAny>>,
        kwargs: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        self.update(iterable, kwargs)?;
        Ok(self)
    }
}
