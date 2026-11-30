use std::{
    hint::unreachable_unchecked,
    iter,
    ops::{ControlFlow, Range},
};

use derive_more::{Constructor, Deref};
use pyo3::{prelude::*, types::PySlice};
use tap::prelude::*;

use crate::{
    bounds::{Bounds, Loc},
    chunks::{ChunkRange, Chunks, VecOfChunks},
    inner::InnerList,
    ops,
    types::VecPy,
};

#[derive(Clone, Copy)]
pub(super) enum Slice {
    Forward(NoStep),
    /// Same items as `Forward`, read in reverse order.
    Backward(NoStep),
    ForwardStep(Step),
    BackwardStep(Step),
    /// Negative step with nothing to iterate (mirrors Python's `range`, which is empty when `start <= stop` for a negative step).
    NoOp,
}
impl Slice {
    pub fn try_new<C: Chunks>(slice: &Bound<'_, PySlice>, list: &InnerList<C>) -> PyResult<Self> {
        let ref_len = list.len();
        let i = slice.indices(ref_len.cast_signed())?;
        let step = i.step.into();
        let count = i.slicelength;
        // The bounds are always increasing. For a negative step, `start` is the lowest item of the slice,
        // so both directions iterate the same grid from `start`.
        let idxs = if i.step > 0 {
            (i.start.cast_unsigned(), i.stop.cast_unsigned())
        } else {
            let lowest = i.start + (i.slicelength.cast_signed() - 1) * i.step;
            (lowest.cast_unsigned(), (i.start + 1).cast_unsigned())
        }
        .conv::<Bounds<usize>>()
        .pipe(|b| SliceIdxs::new(b, ref_len));
        debug_assert!(idxs.stop <= ref_len);
        match (step, count == ref_len) {
            // SAFETY: Constructors guarantee that `step` is not zero (slice.indices raises `ValueError` on `step == 0`).
            (ops::Nb::Zero, _) => unsafe { unreachable_unchecked() },
            _ if count == 0 => Self::NoOp,
            (ops::Nb::One | ops::Nb::GTOne(_), true) => Self::Forward(NoStep::Full),
            (ops::Nb::MinusOne | ops::Nb::LTMinusOne(_), true) => Self::Backward(NoStep::Full),
            (ops::Nb::One, false) => Self::Forward(idxs.into_fwd()),
            (ops::Nb::GTOne(s), false) => Self::ForwardStep(idxs.with_step(list, s, count)),
            (ops::Nb::MinusOne, false) => Self::Backward(idxs.into_fwd()),
            (ops::Nb::LTMinusOne(s), false) => {
                Self::BackwardStep(idxs.with_step(list, s.unsigned_abs(), count))
            }
        }
        .pipe(Ok)
    }
    pub fn extract_from<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) -> VecPy {
        match self {
            Self::NoOp => Vec::new(),
            Self::Forward(fwd) => fwd.extract(py, list),
            Self::ForwardStep(Step::Walk(idxs)) => list.get_stepped::<true>(py, idxs),
            Self::ForwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().step_by(idxs.step).get_all(list, py)
            }
            Self::Backward(fwd) => fwd.extract(py, list).tap_mut(|r| r.reverse()),
            Self::BackwardStep(Step::Walk(idxs)) => list.get_stepped::<false>(py, idxs),
            Self::BackwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().step_by(idxs.step).rev().get_all(list, py)
            }
        }
    }
    pub fn delete_from<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) {
        match self {
            Self::NoOp => {}
            Self::Forward(NoStep::Full) | Self::Backward(NoStep::Full) => list.clear(),
            // Deletes the items of `indices`, which must satisfy `start < stop <= len`, and not cover the whole list.\
            // Only the chunks at both ends of the range are modified, the ones in between are removed at once.
            Self::Forward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs))
            | Self::Backward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs)) => {
                let count = idxs.stop - idxs.start;
                debug_assert!(0 < count && idxs.stop <= list.len && count < list.len);
                let bounds = Bounds::from_idx(list, idxs, count);
                let start_len = list.chunks.keys().len_of_chunk(&bounds.start);
                list.len -= count;
                bounds.into_del_range(start_len).dispatch(py, list);
            }
            // Deletes the `idxs.count` items of a slice with a step in a single pass over the chunks they span,
            // each one compacted in place.
            Self::ForwardStep(Step::Walk(idxs)) | Self::BackwardStep(Step::Walk(idxs)) => {
                let bounds = Bounds::from_idx(list, *idxs, (idxs.count - 1) * idxs.step + 1);
                let touched = bounds.start.pos..bounds.stop.pos + usize::from(bounds.stop.idx > 0);
                list.len -= idxs.count;
                list.lengths.inner.clear();
                // `offset` is the index in the chunk of the next item to delete, carried over to the next chunk.
                touched.clone().fold(bounds.start.idx, |offset, pos| {
                    let len = list.chunks.keys()[pos].len();
                    let stop = if pos == bounds.stop.pos {
                        bounds.stop.idx
                    } else {
                        len
                    };
                    let range = ChunkRange::new(pos, offset.min(stop)..stop);
                    let removed = list.chunks.remove_stepped_in_chunk(&range, idxs.step);
                    (offset + removed * idxs.step).saturating_sub(len)
                });
                // From the right, so that removing or merging a chunk never shifts the ones left to fix.
                touched.rev().for_each(|pos| {
                    if list.chunks.keys()[pos].is_empty() {
                        list.drop_chunks(pos..pos + 1);
                    } else {
                        list.refresh_max(py, pos);
                        list.rebalance_one(py, pos);
                    }
                });
            }
            Self::ForwardStep(Step::Lookup(idxs)) | Self::BackwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().step_by(idxs.step).rev().for_each(|idx| {
                    let loc = list.get_pos_usize(idx);
                    list.delete(py, loc);
                });
            }
        }
    }
}
impl IntoIterator for Bounds<usize> {
    type Item = usize;
    type IntoIter = std::ops::Range<usize>;
    fn into_iter(self) -> Self::IntoIter {
        self.start..self.stop
    }
}

impl Bounds<Loc> {
    fn from_idx<C: Chunks>(list: &InnerList<C>, idxs: SliceIdxs, count: usize) -> Self {
        let first = list.get_start(idxs);
        Self::new(first, list.chunks.keys().advance(first, count))
    }
    /// `start_len` is the length of the chunk of `start`.
    #[inline]
    #[must_use]
    fn into_del_range(self, start_len: usize) -> DelRange {
        let left = || ChunkRange::new(self.start.pos, self.start.idx..start_len);
        let right = || ChunkRange::new(self.stop.pos, 0..self.stop.idx);
        match (
            self.start.pos == self.stop.pos,
            self.start.idx,
            self.stop.idx,
        ) {
            (true, ..) => DelRange::InChunk(ChunkRange::new(
                self.start.pos,
                self.start.idx..self.stop.idx,
            )),
            (false, 0, 0) => DelRange::Whole(self.start.pos..self.stop.pos),
            (false, 0, _) => DelRange::RightCut(self.start.pos..self.stop.pos, right()),
            (false, _, 0) => DelRange::LeftCut(left(), self.start.pos + 1..self.stop.pos),
            (false, _, _) => DelRange::BothCut(left(), self.start.pos + 1..self.stop.pos, right()),
        }
    }
}
#[derive(Constructor, Clone, Copy, Deref)]
pub(super) struct SliceIdxs {
    #[deref]
    indices: Bounds<usize>,
    /// Length of the referenced sequence.
    ref_len: usize,
}
impl SliceIdxs {
    fn with_step<C: Chunks>(self, list: &InnerList<C>, step: usize, count: usize) -> Step {
        let idxs = SliceIdxsWithStep::new(self, step, count);
        if step / *list.load > list.chunks.values().len().ilog2() as usize {
            Step::Lookup(idxs)
        } else {
            Step::Walk(idxs)
        }
    }
    const fn into_fwd(self) -> NoStep {
        if self.indices.stop == self.ref_len {
            NoStep::ToEnd(self)
        } else {
            NoStep::Partial(self)
        }
    }
}
#[derive(Clone, Copy)]
pub(super) enum NoStep {
    /// Whole slice optimization: start to stop slices the whole sorted list.
    Full,
    Partial(SliceIdxs),
    ToEnd(SliceIdxs),
}
impl NoStep {
    fn extract<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) -> VecPy {
        match self {
            Self::Full => list.chunks.values().iter_owned(py).collect::<Vec<_>>(),
            Self::Partial(idxs) => list.fwd_extract::<false>(py, idxs),
            Self::ToEnd(idxs) => list.fwd_extract::<true>(py, idxs),
        }
    }
}
/// How the items of a slice with a step are found and deleted.
#[derive(Clone, Copy)]
pub(super) enum Step {
    /// Walks the chunks from the previous item, and deletes by compacting every chunk the slice spans.
    Walk(SliceIdxsWithStep),
    /// Looks up and deletes each item from the root of the `lengths` tree:
    /// a step can cross more chunks than a lookup visits nodes.
    Lookup(SliceIdxsWithStep),
}

#[derive(Constructor, Clone, Copy, Deref)]
pub(super) struct SliceIdxsWithStep {
    #[deref]
    inner: SliceIdxs,
    step: usize,
    /// Number of items of the slice.
    count: usize,
}
trait ItemsVisitor: DoubleEndedIterator<Item = usize> + Sized {
    fn get_all<C: Chunks>(self, list: &mut InnerList<C>, py: Python<'_>) -> VecPy {
        self.map(|idx| {
            let loc = list.get_pos_usize(idx);
            list.chunks.values().get_at(loc).clone_ref(py)
        })
        .collect()
    }
}
impl<T> ItemsVisitor for T where T: DoubleEndedIterator<Item = usize> {}
/// Deletion of the items from `start` (included) to `stop` (excluded), both given by
/// [`Chunks::advance`](crate::chunks::Chunks::advance).\
/// `stop` is the first kept item, or the end sentinel: the chunk at `stop.pos` always keeps its last item,
/// so its max never changes.
enum DelRange {
    /// `start` and `stop` are in the same chunk, which keeps items after the range.
    InChunk(ChunkRange),
    /// The chunks of the range are removed, and the chunks of `start` and `stop` lose their part of it.
    BothCut(ChunkRange, Range<usize>, ChunkRange),
    /// `stop` starts a chunk, or is the end sentinel.
    LeftCut(ChunkRange, Range<usize>),
    /// `start` starts a chunk.
    RightCut(Range<usize>, ChunkRange),
    /// `start` starts a chunk, and `stop` starts a chunk or is the end sentinel.
    Whole(Range<usize>),
}
impl DelRange {
    #[inline]
    fn dispatch<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) {
        match self {
            Self::InChunk(range) => {
                if list.lengths.is_built() {
                    list.lengths.sub_at(range.pos, range.len());
                }
                list.chunks.remove_range_in_chunk(&range);
                list.rebalance_one(py, range.pos);
            }
            Self::BothCut(left, whole, right) => {
                list.chunks.remove_range_in_chunk(&left);
                list.chunks.remove_range_in_chunk(&right);
                list.refresh_max(py, left.pos);
                list.drop_chunks(whole);
                // Merges the adjacent chunks at `left.pos` and `left.pos + 1` if one of them is too small,
                // then the result with a neighbor if it is still too small.
                // A merged chunk is split back if it exceeds `max_size`, which one split always fixes:
                // one of the two merged chunks was too small.
                if list.is_chunk_small(left.pos) || list.is_chunk_small(left.pos + 1) {
                    list.join_next(py, left.pos);
                    list.rebalance_one(py, left.pos);
                }
            }
            Self::LeftCut(left, whole) => {
                list.chunks.remove_range_in_chunk(&left);
                list.refresh_max(py, left.pos);
                list.drop_chunks(whole);
                list.rebalance_one(py, left.pos);
            }
            Self::RightCut(whole, right) => {
                list.chunks.remove_range_in_chunk(&right);
                list.drop_chunks(whole.clone());
                list.rebalance_one(py, whole.start);
            }
            Self::Whole(whole) => list.drop_chunks(whole),
        }
    }
}

impl<C: Chunks> InnerList<C> {
    /// Removes the chunks of `range`, which changes the number of chunks: `lengths` is cleared.
    fn drop_chunks(&mut self, range: Range<usize>) {
        self.chunks.remove_chunks(range.clone());
        self.maxes.drain(range);
        self.lengths.inner.clear();
    }
    fn get_start(&self, idxs: SliceIdxs) -> Loc {
        if self.lengths.is_built() {
            self.index_is_at(idxs.start)
        } else {
            self.chunks.keys().advance(Loc::default(), idxs.start)
        }
    }
    /// Merges the chunk at `pos` with a neighbor if it is too small.
    fn rebalance_one(&mut self, py: Python<'_>, pos: usize) {
        if self.is_chunk_small(pos) && self.chunks.len() > 1 {
            self.join_next(py, pos.saturating_sub(1));
        }
    }
    fn fwd_extract<const TO_END: bool>(&mut self, py: Python<'_>, idxs: SliceIdxs) -> VecPy {
        let min = self.get_pos_usize(idxs.start);
        let idx = min.idx + (idxs.stop - idxs.start);
        let start_list = &self.chunks.values()[min.pos];
        match (start_list.len() >= idx, TO_END) {
            // Small slice optimization: start index and stop index are within the start list.
            (true, _) => start_list[min.idx..idx]
                .iter()
                .map(|x| x.clone_ref(py))
                .collect(),
            (false, true) => self.get_slice(py, min, self.last_chunk_loc()),
            (false, false) => {
                let max = self.get_pos_usize(idxs.stop);
                self.get_slice(py, min, max)
            }
        }
    }
    /// The `idxs.count` items of a slice with a step, from the one at index `first`.\
    /// Only `first` is looked up: each next item is `idxs.step` items away from the previous one along `next`.
    fn get_stepped<const FWD: bool>(&mut self, py: Python<'_>, idxs: SliceIdxsWithStep) -> VecPy {
        let first = if FWD { idxs.start } else { idxs.stop - 1 };
        let mut loc = self.get_pos_usize(first);
        let vals = self.chunks.values();
        let next = if FWD {
            VecOfChunks::advance
        } else {
            VecOfChunks::retreat
        };
        iter::once(loc)
            .chain((1..idxs.count).map(move |_| {
                loc = next(vals, loc, idxs.step);
                loc
            }))
            .map(|loc| vals.get_at(loc).clone_ref(py))
            .collect()
    }
    fn get_slice(&self, py: Python<'_>, min: Loc, max: Loc) -> VecPy {
        let vals = self.chunks.values();
        vals[min.pos][min.idx..]
            .iter()
            .chain(vals[min.pos + 1..max.pos].iter().flatten())
            .chain(vals[max.pos][0..max.idx].iter())
            .map(|x| x.clone_ref(py))
            .collect()
    }
    fn join_next(&mut self, py: Python<'_>, pos: usize) {
        self.chunks.join_next(pos);
        self.maxes[pos] = self.maxes.remove(pos + 1);
        self.lengths.inner.clear();
        self.expand(py, pos);
    }
    fn is_chunk_small(&self, pos: usize) -> bool {
        self.load.must_merge(self.chunks.keys()[pos].len())
    }
}
impl VecOfChunks {
    /// Location of the item `count` items after `from`, found by walking the chunks from `from.pos`.\
    /// Is `Loc::with_pos(self.len())` if it is past the last item, and never has `idx == len` otherwise.
    fn advance(&self, from: Loc, count: usize) -> Loc {
        self[from.pos..]
            .iter()
            .zip(from.pos..)
            .try_fold(from.idx + count, |rest, (chunk, pos)| {
                if rest < chunk.len() {
                    ControlFlow::Break(Loc::new(pos, rest))
                } else {
                    ControlFlow::Continue(rest - chunk.len())
                }
            })
            .break_value()
            .unwrap_or_else(|| Loc::with_pos(self.len()))
    }
    /// Location of the item `count` items before `from`, found by walking the chunks back from `from.pos`.\
    /// Is the first item if there are fewer than `count` items before `from`.
    fn retreat(&self, from: Loc, count: usize) -> Loc {
        iter::once((from.pos, from.idx))
            .chain(
                self[..from.pos]
                    .iter()
                    .map(|chunk| chunk.len())
                    .enumerate()
                    .rev(),
            )
            .try_fold(count, |rest, (pos, len)| {
                if rest <= len {
                    ControlFlow::Break(Loc::new(pos, len - rest))
                } else {
                    ControlFlow::Continue(rest - len)
                }
            })
            .break_value()
            .unwrap_or_default()
    }
}
