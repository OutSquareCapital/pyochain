use std::range::Range;

use derive_more::{Constructor, Deref, From};
use pyo3::prelude::*;
use tap::{Pipe, TryConv};

use crate::{chunks::Chunks, inner::InnerList};

pub type RawIrangeSpecs<'py> = (
    Option<Bound<'py, PyAny>>,
    Option<Bound<'py, PyAny>>,
    (bool, bool),
);

#[derive(PartialEq, Eq, Default, Clone, Copy, Constructor, Debug, From)]
pub struct Bounds<T> {
    pub start: T,
    pub stop: T,
}
impl Bounds<Option<isize>> {
    #[must_use]
    pub fn try_normalize<C: Chunks>(self, list: &InnerList<C>) -> Option<Range<usize>> {
        if list.is_empty() {
            None
        } else {
            let length = list.len().cast_signed();
            let start = match self.start {
                None => 0,
                Some(s) if s.is_negative() => (s + length).max(0).cast_unsigned(),
                Some(s) => s.cast_unsigned(),
            };
            let stop = match self.stop {
                None => length,
                Some(s) if s.is_negative() => s + length,
                Some(s) => s.min(length),
            };
            if start.cast_signed() >= stop {
                None
            } else {
                Some((start..stop.cast_unsigned()).into())
            }
        }
    }
}
#[derive(Constructor, Deref, PartialEq, Eq, Default, Clone, Copy, Debug, PartialOrd, Ord)]
pub struct At<T = usize> {
    pub pos: usize,
    #[deref]
    pub idx: T,
}
pub type Loc = At<usize>;
pub type AtRange = At<Range<usize>>;
impl Loc {
    pub(super) fn into_index<C: Chunks>(self, list: &mut InnerList<C>) -> usize {
        if self.pos == 0 {
            self.idx
        } else {
            list.may_build();
            list.lengths.loc_at(&self)
        }
    }
}
impl From<Index> for Loc {
    fn from(index: Index) -> Self {
        Self::new(0, index.0)
    }
}
#[derive(From, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Deref)]
pub(super) struct Index(usize);
impl Index {
    #[inline]
    pub fn try_into_loc<C: Chunks>(list: &mut InnerList<C>, index: isize) -> Option<Loc> {
        (!list.is_empty())
            .then_some(index)?
            .try_conv::<usize>()
            .ok()
            .pipe(|i| match i {
                Some(i) if i >= list.len() => None,
                Some(i) => Some(Self(i).into_loc_mut(list)),
                // Negative index in the last chunk
                None if -list.chunks.last_chunk_len().cast_signed() <= index => {
                    let idx = (list.chunks.last_chunk_len().cast_signed() + index).cast_unsigned();
                    Some(Loc::new(list.chunks.len() - 1, idx))
                }
                // Negative index in the middle chunks, we need to build the lengths and find the position
                None => list
                    .len()
                    .checked_add_signed(index)
                    .map(Index)
                    .map(|index| index.into_loc_mut(list)),
            })
    }
    #[inline]
    pub(super) fn into_loc_mut(self, list: &mut InnerList<impl Chunks>) -> Loc {
        debug_assert!(self.0 < list.len());
        if self.0 < list.chunks.first_chunk_len() {
            self.into()
        } else {
            list.may_build();
            list.lengths.pos_at(*self)
        }
    }
    #[inline]
    pub(super) fn into_loc(self, list: &InnerList<impl Chunks>) -> Loc {
        debug_assert!(self.0 < list.len() && list.lengths.is_built());
        if self.0 < list.chunks.first_chunk_len() {
            self.into()
        } else {
            list.lengths.pos_at(*self)
        }
    }
}
pub trait LocIdx: Copy {
    fn remove_in<T>(self, vec: &mut Vec<T>);
    fn count(self) -> usize;
    fn end(self) -> usize;
}
impl LocIdx for usize {
    #[inline(always)]
    fn remove_in<T>(self, vec: &mut Vec<T>) {
        vec.remove(self);
    }
    #[inline(always)]
    fn count(self) -> usize {
        1
    }
    #[inline(always)]
    fn end(self) -> usize {
        self + 1
    }
}
impl LocIdx for Range<usize> {
    #[inline(always)]
    fn remove_in<T>(self, vec: &mut Vec<T>) {
        vec.drain(self);
    }
    #[inline(always)]
    fn count(self) -> usize {
        self.end - self.start
    }
    #[inline(always)]
    fn end(self) -> usize {
        self.end
    }
}
