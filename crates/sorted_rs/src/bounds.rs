use std::range::Range;

use derive_more::{Constructor, From};
use pyo3::prelude::*;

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
#[derive(PartialEq, Eq, Default, Clone, Copy, Constructor, Debug, PartialOrd, Ord)]
pub struct Loc {
    pub pos: usize,
    pub idx: usize,
}
impl Loc {
    #[must_use]
    pub const fn with_idx(idx: usize) -> Self {
        Self::new(0, idx)
    }
    #[must_use]
    pub const fn with_pos(pos: usize) -> Self {
        Self::new(pos, 0)
    }
    pub(super) fn into_index<C: Chunks>(self, list: &mut InnerList<C>) -> usize {
        if self.pos == 0 {
            self.idx
        } else {
            list.may_build();
            list.lengths.loc_at(&self)
        }
    }
}
