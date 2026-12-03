use std::{borrow::Borrow, range::Range};

use derive_more::Constructor;
use pyo3::prelude::*;

use crate::{
    bisect::Bisect,
    bounds::Loc,
    chunks::Chunks,
    item::{Item, KeyFunc},
    list::List,
};

/// A value located at the left bisect of its key.
#[derive(Constructor)]
pub(super) struct Search<'a, 'py: 'a, C: Chunks> {
    loc: Loc,
    key: <<C::Item as Item>::Func as KeyFunc>::Key<'a, 'py>,
    value: &'a Bound<'py, PyAny>,
}
impl<'a, 'py: 'a, C: Chunks> Search<'a, 'py, C> {
    /// Locations holding the value, from `self.loc` and as long as the keys are equal to its key.
    pub(super) fn matches(&self, chunks: &C) -> impl Iterator<Item = PyResult<Loc>> {
        let keys = chunks.keys();
        let values = chunks.values();
        std::iter::successors(Some(self.loc), move |&loc| keys.checked_loc_after(loc))
            .map_while(move |loc| match keys.eq_at(loc, self.key.borrow()) {
                Ok(true) => Some(Ok(loc)),
                Ok(false) => None,
                Err(e) => Some(Err(e)),
            })
            .filter_map(move |found| match found {
                Ok(loc) if C::Item::BY_KEY => Some(Ok(loc)),
                Ok(loc) => match values.eq_at(loc, self.value) {
                    Ok(true) => Some(Ok(loc)),
                    Ok(false) => None,
                    Err(e) => Some(Err(e)),
                },
                Err(e) => Some(Err(e)),
            })
    }
    pub(super) fn count(&self, list: &mut List<C>) -> PyResult<usize> {
        if C::Item::BY_KEY {
            match Bisect::right(list, self.value)? {
                Bisect::MaxesLen(_) => {
                    Ok(list.len() - list.lengths.index_of(list.chunks.values(), self.loc))
                }
                Bisect::AtLoc(right) => {
                    if self.loc.pos == right.pos {
                        Ok(right.idx - self.loc.idx)
                    } else {
                        let right_idx = list.lengths.index_of(list.chunks.values(), right);
                        let left_idx = list.lengths.index_of(list.chunks.values(), self.loc);
                        Ok(right_idx - left_idx)
                    }
                }
            }
        } else {
            self.matches(&list.chunks)
                .try_fold(0, |total, found| found.map(|_| total + 1))
        }
    }
    pub(super) fn index(
        &self,
        list: &mut List<C>,
        indices: Range<usize>,
    ) -> PyResult<Option<usize>> {
        if C::Item::BY_KEY {
            let placement = self
                .matches(&list.chunks)
                .map(|found| {
                    found.map(|loc| {
                        Placement::new(indices, list.lengths.index_of(list.chunks.values(), loc))
                    })
                })
                .next()
                .transpose()?;
            placement
                .and_then(|placement| match placement {
                    Placement::Within(index) => Some(Ok(index)),
                    Placement::Before => list
                        .bisect_by_key::<false>(self.value)
                        .map(|pos| (indices.start < pos).then_some(indices.start))
                        .transpose(),
                    Placement::After => None,
                })
                .transpose()
        } else {
            self.matches(&list.chunks)
                .map(|found| {
                    found.map(|loc| {
                        Placement::new(indices, list.lengths.index_of(list.chunks.values(), loc))
                    })
                })
                .find(|placement| !matches!(placement, Ok(Placement::Before)))
                .transpose()
                .map(|placement| {
                    placement.and_then(|placement| match placement {
                        Placement::Within(index) => Some(index),
                        Placement::Before | Placement::After => None,
                    })
                })
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Placement {
    Before,
    Within(usize),
    After,
}
impl Placement {
    pub const fn new(range: Range<usize>, index: usize) -> Self {
        if index < range.start {
            Self::Before
        } else if index < range.end {
            Self::Within(index)
        } else {
            Self::After
        }
    }
}
