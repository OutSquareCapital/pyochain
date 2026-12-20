use crate::{
    bisect::Bisect,
    bounds::{Bounds, Index, Loc, RawIrangeSpecs},
    chunks::Chunks,
    item::KeyFunc,
    iter::{BoundedFwd, PySortedIter, core::InnerRef, cursor::Cursor},
    list::RawList,
    pyclasses::CollectionLocked,
    types::Pair,
};
use pyo3::prelude::*;
use pyo3_ext::prelude::*;
use tap::prelude::*;

pub type RawRangeIdxs = Pair<Option<isize>>;
type IterBounds = Option<PyResult<Pair<Loc>>>;

#[derive(Debug)]
pub struct Builder<'a, 'py, T: CollectionLocked> {
    pyref: &'a Bound<'py, T>,
    inner: &'a T,
    bounds: IterBounds,
}
impl<'a, 'py, T: CollectionLocked> Builder<'a, 'py, T>
where
    T: CollectionLocked,
{
    #[must_use]
    pub fn new(pyref: &'a Bound<'py, T>) -> Self {
        Self {
            pyref,
            inner: pyref.get(),
            bounds: None,
        }
    }
    pub fn build<I>(self) -> PyResult<Bound<'py, I>>
    where
        I: PySortedIter<Inner = BoundedFwd>,
    {
        let (min, max) = self.bounds.transpose()?.unwrap_or_default();
        InnerRef::from_owner(self.pyref, self.inner)
            .into_iterator(min.conv::<Cursor>().into_bounded(max.into()))
            .conv::<I>()
            .init()
            .into_bound(self.pyref.py())
    }
    #[must_use]
    pub fn islice(mut self, specs: RawRangeIdxs) -> Self {
        self.bounds = self
            .inner
            .as_ref()
            .read(self.pyref.py())
            .list
            .islice_bounds(specs.conv::<Bounds<_>>());
        self
    }
    pub fn irange<const BY_KEY: bool>(mut self, specs: RawIrangeSpecs) -> PyResult<Self> {
        let bounds = if BY_KEY {
            self.inner.as_ref().func.irange(specs)?
        } else {
            specs.conv::<IrangeBounds>()
        };
        self.bounds = self
            .inner
            .as_ref()
            .read(self.pyref.py())
            .list
            .irange_bounds(bounds);
        Ok(self)
    }
}
impl<C: Chunks> RawList<C> {
    fn irange_bounds(&self, specs: IrangeBounds<'_>) -> IterBounds {
        if self.is_empty() {
            None
        } else {
            let min = match specs.start {
                None => Ok(Loc::default()),
                Some(BoundKind::Inclusive(m)) => self.get_bound::<true, false>(&m)?,
                Some(BoundKind::Exclusive(m)) => self.get_bound::<false, false>(&m)?,
            };
            let max = match specs.stop {
                None => Ok(self.chunks.last_chunk_loc()),
                Some(BoundKind::Inclusive(m)) => self.get_bound::<false, true>(&m)?,
                Some(BoundKind::Exclusive(m)) => self.get_bound::<true, true>(&m)?,
            };
            match (min, max) {
                (_, Err(e)) | (Err(e), _) => Some(Err(e)),
                (Ok(min), Ok(max)) if min >= max => None,
                (Ok(min), Ok(max)) => Some(Ok((min, max))),
            }
        }
    }
    fn islice_bounds(&self, specs: Bounds<Option<isize>>) -> IterBounds {
        specs.try_normalize(self).map(|range| {
            let min = range.start.conv::<Index>().into_loc(self);
            let max = if range.end == self.len() {
                self.chunks.last_chunk_loc()
            } else {
                range.end.conv::<Index>().into_loc(self)
            };
            Ok((min, max))
        })
    }
    fn get_bound<const LEFT: bool, const MAX: bool>(
        &self,
        value: &Bound<'_, PyAny>,
    ) -> Option<PyResult<Loc>> {
        Bisect::try_new::<LEFT>(self, value)?
            .map(|x| match x {
                Bisect::MaxesLen(_) if MAX => Some(self.chunks.last_chunk_loc()),
                Bisect::MaxesLen(_) => None,
                Bisect::AtLoc(loc) => Some(loc),
            })
            .transpose()
    }
}
pub type IrangeBounds<'py> = Bounds<Option<BoundKind<'py>>>;
impl<'py> From<RawIrangeSpecs<'py>> for IrangeBounds<'py> {
    fn from((min, max, (incl_min, incl_max)): RawIrangeSpecs<'py>) -> Self {
        Self::new(BoundKind::new(min, incl_min), BoundKind::new(max, incl_max))
    }
}
impl<'py> IrangeBounds<'py> {
    pub fn with_keys(values: impl Into<Self>, func: &Bound<'py, PyAny>) -> PyResult<Self> {
        let mut slf = values.into();
        slf.start = slf.start.map(|x| x.with_key(func)).transpose()?;
        slf.stop = slf.stop.map(|x| x.with_key(func)).transpose()?;
        Ok(slf)
    }
}

#[derive(Debug, Clone)]
pub enum BoundKind<'py> {
    Inclusive(Bound<'py, PyAny>),
    Exclusive(Bound<'py, PyAny>),
}
impl<'py> BoundKind<'py> {
    #[inline]
    fn new(value: Option<Bound<'py, PyAny>>, inclusive: bool) -> Option<Self> {
        match (value, inclusive) {
            (None, _) => None,
            (Some(v), true) => Some(Self::Inclusive(v)),
            (Some(v), false) => Some(Self::Exclusive(v)),
        }
    }
    #[inline]
    fn with_key<'a>(self, key: &'a Bound<'py, PyAny>) -> PyResult<Self> {
        match self {
            Self::Inclusive(value) => key.call1((value,)).map(Self::Inclusive),
            Self::Exclusive(value) => key.call1((value,)).map(Self::Exclusive),
        }
    }
}
