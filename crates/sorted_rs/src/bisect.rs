use pyo3::{basic::CompareOp, prelude::*};
use pyo3_ext::prelude::PyAnyExtMethods;
use std::ops::Not;
use tap::prelude::*;

use crate::{bounds::Loc, chunks::ChunksMethods, inner::InnerList, item::Item};

/// Output of a bisect operation.\
/// May fail if the `__lt__` dunder can raise an exception.
type BisectRes = PyResult<usize>;

pub enum Bisect {
    Empty,
    /// hold the last position of the maxes list.
    MaxesLen(usize),
    AtLoc(Loc),
}
impl Bisect {
    #[inline(always)]
    pub fn new<const LEFT: bool, C>(list: &InnerList<C>, value: &Bound<'_, PyAny>) -> PyResult<Self>
    where
        C: ChunksMethods,
    {
        if list.is_empty() {
            Ok(Self::Empty)
        } else {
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
    }
    pub fn by_key(self, list: &mut InnerList<impl ChunksMethods>) -> usize {
        match self {
            Self::Empty => 0,
            Self::MaxesLen(_) => list.len(),
            Self::AtLoc(loc) => loc.into_index(list),
        }
    }
    pub fn append<C: ChunksMethods>(self, py: Python<'_>, list: &mut InnerList<C>, item: C::Item) {
        match self {
            Self::Empty => {
                list.maxes.push(item.key().clone().unbind());
                list.chunks.push_new_chunk(item);
            }
            Self::MaxesLen(pos) => {
                list.maxes[pos] = item.key().clone().unbind();
                list.chunks.push_in_chunk(pos, item);
                list.expand(py, pos);
            }
            Self::AtLoc(loc) => list.insert_in_chunk(py, loc, item),
        }
    }
    pub fn on_index(self) -> Option<Loc> {
        match self {
            Self::Empty => unreachable!(),
            Self::MaxesLen(_) => None,
            Self::AtLoc(loc) => Some(loc),
        }
    }
    pub fn get_bound<const MAX: bool>(self, list: &InnerList<impl ChunksMethods>) -> Option<Loc> {
        match self {
            Self::MaxesLen(_) if MAX => Some(list.last_chunk_loc()),
            Self::Empty | Self::MaxesLen(_) => None,
            Self::AtLoc(loc) => Some(loc),
        }
    }
}

/// bisect function, adapted from the Python standard library's bisect module.
#[inline(always)]
pub fn bisect<const LEFT: bool>(list: &[Py<PyAny>], item: &Bound<'_, PyAny>) -> BisectRes {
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
fn resolve<F>(vec: &[Py<PyAny>], item: &Bound<'_, PyAny>, mut func: F) -> BisectRes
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
