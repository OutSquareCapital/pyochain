//! Logical kinds of operations for sorted lists.\
//! Those enums allow to first make cheap conditional checks, and then match them on clearly named branches in a flat match statement, instead of having nested if statements with complex conditions.\
//! More importantly, they factorize the common logic between the `SortedList` and `SortedKeyList` implementations.\
//! They have very similar conditional checks, but different actions to take on each branch.
//! ## Note to contributors
//! As the codebase evolves, the actual internal implementation are drifting away from the original `sortedcontainers` implementation,\
//! not only in purely architectural abstractions, just like this module (factorizing boolean control flow into named enums), but also in actual runtime computations.\
//! As such, distrubuting logic by **module**, like [`delete`][] and [`list_update`][] is preferred over this way.W
use tap::prelude::*;

use crate::{bounds::Loc, chunks::ChunksMethods, inner::InnerList};

#[derive(Debug, Clone, Copy)]
pub(super) enum Nb {
    GTOne(usize),
    One,
    Zero,
    MinusOne,
    LTMinusOne(isize),
}
impl From<isize> for Nb {
    fn from(value: isize) -> Self {
        match value {
            0 => Self::Zero,
            1 => Self::One,
            -1 => Self::MinusOne,
            _ if value > 1 => Self::GTOne(value.cast_unsigned()),
            _ => Self::LTMinusOne(value),
        }
    }
}

/// Used in `expand`
pub enum Expand {
    MustSplit,
    IdxBuilt,
    NoOp,
}
impl Expand {
    #[inline(always)]
    #[must_use]
    pub fn new<C: ChunksMethods>(data: &InnerList<C>, pos: usize) -> Self {
        if data.chunks.keys()[pos].len() > data.load.max_size() {
            Self::MustSplit
        } else if data.lengths.is_built() {
            Self::IdxBuilt
        } else {
            Self::NoOp
        }
    }
}

// Used in `pop` and `get_item`
pub(super) enum Locate {
    Empty,
    Last,
    First,
    InFirstList(usize),
    InLastList(isize),
    InOtherList(usize),
    InOtherListNeg(isize),
}
impl Locate {
    #[inline]
    pub fn new<C: ChunksMethods>(list: &InnerList<C>, index: isize) -> Self {
        match (list.len, index.conv::<Nb>()) {
            (1, Nb::Zero | Nb::MinusOne) => Self::First,
            (0 | 1, _) => Self::Empty,
            (_, Nb::Zero) => Self::First,
            (_, Nb::MinusOne) => Self::Last,
            (_, Nb::One) if 1 < list.chunks.values()[0].len() => Self::InFirstList(1),
            (_, Nb::One) => Self::InOtherList(1),
            (_, Nb::GTOne(i)) if i < list.chunks.values()[0].len() => Self::InFirstList(i),
            (_, Nb::LTMinusOne(i))
                if -list.chunks.values().last().unwrap().len().cast_signed() < i =>
            {
                Self::InLastList(i)
            }
            (_, Nb::GTOne(i)) => Self::InOtherList(i),
            (_, Nb::LTMinusOne(i)) => Self::InOtherListNeg(i),
        }
    }
    pub(super) fn into_loc<C: ChunksMethods>(self, list: &mut InnerList<C>) -> Option<Loc> {
        match self {
            Self::Empty => None,
            Self::Last => {
                let pos = list.chunks.len() - 1;
                let idx = list.chunks.keys()[pos].len() - 1_usize;
                Some(Loc::new(pos, idx))
            }
            Self::First => Some(Loc::with_idx(0)),
            Self::InFirstList(i) => Some(Loc::with_idx(i)),
            Self::InLastList(i) => {
                let pos = list.chunks.len() - 1;
                let idx = (list.chunks.values()[pos].len().cast_signed() + i).cast_unsigned();
                Some(Loc::new(pos, idx))
            }
            Self::InOtherList(i) => list.try_get_pos_usize(i),
            Self::InOtherListNeg(i) => list.get_pos(i),
        }
    }
}
