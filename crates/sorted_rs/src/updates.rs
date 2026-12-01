use crate::{
    bounds::Loc,
    chunks::{Chunks, VecOfChunks},
    inner::InnerList,
};
use pyo3::prelude::*;
use tap::prelude::*;
pub enum Delete {
    LenSupToMin,
    ManySublists(Merge),
    NonEmpty,
    Empty,
}
impl Delete {
    #[inline(always)]
    #[must_use]
    pub fn new<C: Chunks>(list: &InnerList<C>, pos: usize) -> Self {
        let remaining = list.chunks.len_at_pos(pos) - 1;
        if !list.load.must_merge(remaining) {
            Self::LenSupToMin
        } else if list.chunks.keys().len() > 1 {
            match (pos, remaining) {
                (0, 0) => Merge::NextReplacesFirst,
                (0, _) => Merge::NextIntoFirst,
                _ => Merge::IntoPrev,
            }
            .pipe(Self::ManySublists)
        } else if remaining == 0 {
            Self::Empty
        } else {
            Self::NonEmpty
        }
    }
    #[inline]
    pub fn dispatch<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>, loc: Loc) {
        match self {
            Self::LenSupToMin => {
                list.remove_in_chunk(py, loc);
                if list.lengths.is_built() {
                    list.lengths.sub_at(loc.pos, 1);
                }
            }
            Self::ManySublists(merge) => {
                let prev = list.chunks.merge(loc, merge);
                list.maxes.remove(prev + 1);
                list.lengths.inner.clear();
                list.refresh_max(py, prev);
                Expand::new(list, prev).expand(py, list);
            }
            Self::NonEmpty => list.remove_in_chunk(py, loc),
            Self::Empty => {
                list.maxes.remove(loc.pos);
                list.lengths.inner.clear();
                list.chunks.remove_chunk(loc.pos);
            }
        }
    }
}
/// How the sublist of the deleted item is merged with a neighbor.
#[derive(Clone, Copy)]
pub enum Merge {
    /// The item's sublist (`pos > 0`) goes into the previous one.
    IntoPrev,
    /// The item is in the first sublist, which keeps other items: the second one goes into it.
    NextIntoFirst,
    /// The item is the only one of the first sublist: the second one replaces it.
    NextReplacesFirst,
}
impl Merge {
    /// Removes the item at `loc`, and merges its sublist with a neighbor as `merge` says.\
    /// Returns the position of the merged sublist. The other one is removed, and was right after it.
    #[inline]
    pub(super) fn remove(self, values: &mut VecOfChunks, loc: Loc) -> usize {
        match self {
            Self::IntoPrev => {
                let mut rest = values.remove(loc.pos).into_vec();
                rest.remove(loc.idx);
                values[loc.pos - 1].append(&mut rest);
                loc.pos - 1
            }
            Self::NextIntoFirst => {
                let mut next = values.remove(1).into_vec();
                let first = &mut values[0];
                first.remove(loc.idx);
                first.append(&mut next);
                0
            }
            Self::NextReplacesFirst => {
                values[0] = values.remove(1);
                0
            }
        }
    }
}

pub(super) enum Expand {
    MustSplit(usize),
    IdxBuilt(usize),
    NoOp,
}
impl Expand {
    #[inline(always)]
    #[must_use]
    pub fn new<C: Chunks>(list: &InnerList<C>, pos: usize) -> Self {
        if list.load.must_split(list.chunks.len_at_pos(pos)) {
            Self::MustSplit(pos)
        } else if list.lengths.is_built() {
            Self::IdxBuilt(pos)
        } else {
            Self::NoOp
        }
    }
    #[inline(always)]
    pub(crate) fn expand<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) {
        match self {
            Self::MustSplit(pos) => {
                let load = *list.load;
                let last_max = list.chunks.split(py, pos, load);
                list.maxes.insert(pos + 1, last_max);
                list.refresh_max(py, pos);
                list.lengths.inner.clear();
            }
            Self::IdxBuilt(pos) => list.lengths.add_at(pos, 1),
            Self::NoOp => (),
        }
    }
}
