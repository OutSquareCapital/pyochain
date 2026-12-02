use pyo3::{basic::CompareOp, prelude::*};
use pyo3_ext::prelude::PyAnyExtMethods;
use std::ops::Not;
use tap::prelude::*;

use crate::{bounds::Loc, chunks::Chunks, inner::InnerList};

/// Output of a bisect operation.\
/// May fail if the `__lt__` dunder can raise an exception.
pub type BisectRes = Option<PyResult<Bisect>>;

pub enum Bisect {
    /// hold the last position of the maxes list.
    MaxesLen(usize),
    AtLoc(Loc),
}
impl Bisect {
    #[inline(always)]
    pub fn try_new<const LEFT: bool>(
        list: &InnerList<impl Chunks>,
        value: &Bound<'_, PyAny>,
    ) -> BisectRes {
        (!list.is_empty()).then(|| Self::new::<LEFT>(list, value))
    }
    #[inline(always)]
    pub fn right(list: &InnerList<impl Chunks>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::new::<false>(list, value)
    }
    #[inline(always)]
    fn new<const LEFT: bool>(
        list: &InnerList<impl Chunks>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let pos = bisect::<LEFT>(&list.maxes, value)?;
        if pos == list.maxes.len() {
            Ok(Self::MaxesLen(pos - 1))
        } else {
            list.chunks.keys()[pos]
                .pipe_deref(|v| bisect::<LEFT>(v, value))
                .map(|idx| Loc::new(pos, idx))
                .map(Self::AtLoc)
        }
    }
    pub fn by_key(self, list: &mut InnerList<impl Chunks>) -> usize {
        match self {
            Self::MaxesLen(_) => list.len(),
            Self::AtLoc(loc) => loc.into_index(list),
        }
    }
    pub fn on_index(self) -> Option<Loc> {
        match self {
            Self::MaxesLen(_) => None,
            Self::AtLoc(loc) => Some(loc),
        }
    }
}

/// bisect function, adapted from the Python standard library's bisect module.
#[inline(always)]
pub fn bisect<const LEFT: bool>(list: &[Py<PyAny>], item: &Bound<'_, PyAny>) -> PyResult<usize> {
    if LEFT {
        resolve(list, item, |item, mid| {
            mid.rich_compare_bool(item, CompareOp::Lt).map(Not::not)
        })
    } else {
        resolve(list, item, |item, mid| {
            item.rich_compare_bool(mid, CompareOp::Lt)
        })
    }
}

#[inline(always)]
fn resolve<F>(vec: &[Py<PyAny>], item: &Bound<'_, PyAny>, mut func: F) -> PyResult<usize>
where
    F: FnMut(&Bound<'_, PyAny>, &Bound<'_, PyAny>) -> PyResult<bool>,
{
    let py = item.py();
    let mut high = vec.len();
    let mut low = 0;
    while low < high {
        let mid = low.midpoint(high);
        if func(item, vec[mid].bind(py))? {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    Ok(low)
}
