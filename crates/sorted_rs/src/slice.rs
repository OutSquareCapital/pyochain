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
        let idxs = SliceIdxs::new(i.conv::<Bounds<usize>>(), ref_len);
        debug_assert!(idxs.stop <= ref_len);
        match step {
            // SAFETY: Constructors guarantee that `step` is not zero (slice.indices raises `ValueError` on `step == 0`).
            ops::Nb::Zero => unsafe { unreachable_unchecked() },
            _ if idxs.start >= idxs.stop => Self::NoOp,
            ops::Nb::One => Self::Forward(idxs.into_fwd()),
            ops::Nb::GTOne(s) => Self::ForwardStep(idxs.with_step(list, s, count)),
            ops::Nb::MinusOne => Self::Backward(idxs.into_fwd()),
            ops::Nb::LTMinusOne(s) => {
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
                idxs.into_iter().rev().step_by(idxs.step).get_all(list, py)
            }
        }
    }
    pub fn delete_from<C: Chunks>(self, py: Python<'_>, list: &mut InnerList<C>) {
        match self {
            Self::NoOp => {}
            Self::Forward(NoStep::Full) | Self::Backward(NoStep::Full) => list.clear(),
            Self::Forward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs))
            | Self::Backward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs)) => {
                // Deletes the items of `indices`, which must satisfy `start < stop <= len`, and not cover the whole list.\
                // Only the chunks at both ends of the range are modified, the ones in between are removed at once.
                let count = idxs.stop - idxs.start;
                debug_assert!(0 < count && idxs.stop <= list.len && count < list.len);
                let start = if list.lengths.is_built() {
                    list.get_pos_usize(idxs.start)
                } else {
                    list.chunks.keys().advance(Loc::default(), idxs.start)
                };
                let stop = list.chunks.keys().advance(start, count);
                let start_len = list.chunks.keys().len_of_chunk(&start);
                list.len -= count;
                Bounds::new(start, stop)
                    .into_del_range(start_len)
                    .dispatch(py, list);
            }
            Self::ForwardStep(Step::Walk(idxs)) => list.delete_stepped::<true>(py, idxs),
            Self::BackwardStep(Step::Walk(idxs)) => list.delete_stepped::<false>(py, idxs),
            Self::ForwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().step_by(idxs.step).rev().del_all(list, py);
            }
            Self::BackwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().rev().step_by(idxs.step).del_all(list, py);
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
        let to_end = self.indices.stop == self.ref_len;
        match (to_end, self.indices.start == 0) {
            (true, true) => NoStep::Full,
            (true, false) => NoStep::ToEnd(self),
            (false, _) => NoStep::Partial(self),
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
    fn del_all<C: Chunks>(self, list: &mut InnerList<C>, py: Python<'_>) {
        self.for_each(|idx| {
            let loc = list.get_pos_usize(idx);
            list.delete(py, loc);
        });
    }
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
            Self::InChunk(cut) => {
                if list.lengths.is_built() {
                    list.lengths.sub_at(cut.pos, cut.inner.len());
                }
                list.chunks.remove_range_in_chunk(&cut);
                list.rebalance_one(py, cut.pos);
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
    /// Deletes the `idxs.count` items of a slice with a step in a single pass over the chunks they span,
    /// each one compacted in place.\
    /// Both directions delete the same items: from the lowest one, `idxs.step` items apart.
    fn delete_stepped<const FWD: bool>(&mut self, py: Python<'_>, idxs: SliceIdxsWithStep) {
        if idxs.count == self.len {
            self.clear();
        } else {
            let span = (idxs.count - 1) * idxs.step;
            let lowest = if FWD {
                idxs.start
            } else {
                idxs.stop - 1 - span
            };
            let first = if self.lengths.is_built() {
                self.get_pos_usize(lowest)
            } else {
                self.chunks.keys().advance(Loc::default(), lowest)
            };
            let last = self.chunks.keys().advance(first, span);
            self.len -= idxs.count;
            self.lengths.inner.clear();
            // `idx` is the location in the chunk of the next item to delete, carried over to the next chunk.
            (first.pos..=last.pos).fold(first.idx, |idx, pos| {
                let len = self.chunks.keys()[pos].len();
                let stop = if pos == last.pos { last.idx + 1 } else { len };
                let removed =
                    self.chunks
                        .remove_stepped_in_chunk(pos, idx.min(stop)..stop, idxs.step);
                (idx + removed * idxs.step).saturating_sub(len)
            });
            // From the right, so that removing or merging a chunk never shifts the ones left to fix.
            (first.pos..=last.pos).rev().for_each(|pos| {
                if self.chunks.keys()[pos].is_empty() {
                    self.drop_chunks(pos..pos + 1);
                } else {
                    self.refresh_max(py, pos);
                    self.rebalance_one(py, pos);
                }
            });
        }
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
