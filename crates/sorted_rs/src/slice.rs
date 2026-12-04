use std::{iter, ops::ControlFlow, range::Range};

use derive_more::{Constructor, Deref, IntoIterator};
use pyo3::{prelude::*, types::PySlice};
use tap::prelude::*;

use crate::{
    bounds::{At, AtRange, Bounds, Index, Loc},
    chunks::{Chunks, ChunksByVal},
    list::List,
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
    pub fn try_new<C: Chunks>(slice: &Bound<'_, PySlice>, list: &List<C>) -> PyResult<Self> {
        let ref_len = list.len();
        let i = slice.indices(ref_len.cast_signed())?;
        // The bounds are always increasing. For a negative step, `start` is the lowest item of the slice,
        // so both directions iterate the same grid from `start`.
        let idxs = if i.step > 0 {
            i.start.cast_unsigned()..i.stop.cast_unsigned()
        } else {
            let lowest = i.start + (i.slicelength.cast_signed() - 1) * i.step;
            lowest.cast_unsigned()..(i.start + 1).cast_unsigned()
        }
        .conv::<Range<usize>>()
        .pipe(|r| SliceIdxs::new(r, i.slicelength));
        debug_assert!(idxs.end <= ref_len);
        match (i.step.try_conv::<usize>().ok(), idxs.len == ref_len) {
            _ if idxs.len == 0 => Self::NoOp,
            (Some(_), true) => Self::Forward(NoStep::Full),
            (None, true) => Self::Backward(NoStep::Full),
            (Some(1), false) => Self::Forward(idxs.into_fwd(ref_len)),
            (Some(s), false) => Self::ForwardStep(idxs.with_step(list, s)),
            (None, false) if i.step == -1 => Self::Backward(idxs.into_fwd(ref_len)),
            (None, false) => Self::BackwardStep(idxs.with_step(list, i.step.unsigned_abs())),
        }
        .pipe(Ok)
    }
    pub fn extract_from<C: Chunks>(self, py: Python<'_>, list: &mut List<C>) -> VecPy {
        match self {
            Self::NoOp => Vec::new(),
            Self::Forward(fwd) => fwd.extract(py, list),
            Self::Backward(fwd) => fwd.extract(py, list).tap_mut(|r| r.reverse()),
            Self::ForwardStep(Step::Walk(idxs)) => list.get_stepped::<true>(py, idxs),
            Self::ForwardStep(Step::Lookup(idxs)) => idxs.into_iter().get_all(list, py),
            Self::BackwardStep(Step::Walk(idxs)) => list.get_stepped::<false>(py, idxs),
            Self::BackwardStep(Step::Lookup(idxs)) => idxs.into_iter().rev().get_all(list, py),
        }
    }
    pub fn delete_from<C: Chunks>(self, py: Python<'_>, list: &mut List<C>) {
        match self {
            Self::NoOp => {}
            Self::Forward(NoStep::Full) | Self::Backward(NoStep::Full) => list.clear(),
            Self::Forward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs))
            | Self::Backward(NoStep::Partial(idxs) | NoStep::ToEnd(idxs)) => {
                DelRange::find_in(list, idxs).apply_on(py, list);
            }
            Self::ForwardStep(Step::Walk(idxs)) | Self::BackwardStep(Step::Walk(idxs)) => {
                DelStepped::find_in(list, idxs).apply_on(py, list);
            }
            Self::ForwardStep(Step::Lookup(idxs)) | Self::BackwardStep(Step::Lookup(idxs)) => {
                idxs.into_iter().rev().for_each(|idx| {
                    idx.conv::<Index>().into_loc_mut(list).pipe(|loc| {
                        list.len -= 1;
                        list.shrink(py, loc);
                    });
                });
            }
        }
    }
}
impl Bounds<Loc> {
    fn from_idx<C: Chunks>(list: &List<C>, idxs: SliceIdxs, count: usize) -> Self {
        let first = if list.lengths.is_built() {
            idxs.start.conv::<Index>().into_loc(list)
        } else {
            list.chunks.keys().advance(Loc::default(), idxs.start)
        };
        Self::new(first, list.chunks.keys().advance(first, count))
    }
}
#[derive(Constructor, Clone, Copy, Deref, IntoIterator, Debug)]
pub(super) struct SliceIdxs {
    #[deref]
    #[into_iterator]
    indices: Range<usize>,
    len: usize,
}
impl SliceIdxs {
    fn with_step<C: Chunks>(self, list: &List<C>, step: usize) -> Step {
        let idxs = SliceIdxsWithStep::new(self, step);
        if step / *list.load > list.chunks.values().len().ilog2() as usize {
            Step::Lookup(idxs)
        } else {
            Step::Walk(idxs)
        }
    }
    const fn into_fwd(self, ref_len: usize) -> NoStep {
        if self.indices.end == ref_len {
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
    fn extract<C: Chunks>(self, py: Python<'_>, list: &mut List<C>) -> VecPy {
        match self {
            Self::Full => list.chunks.values().iter_owned(py).collect(),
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

#[derive(Constructor, Clone, Copy, Deref, Debug)]
pub(super) struct SliceIdxsWithStep {
    #[deref]
    inner: SliceIdxs,
    step: usize,
}
impl IntoIterator for SliceIdxsWithStep {
    type Item = usize;
    type IntoIter = std::iter::StepBy<std::range::RangeIter<usize>>;
    fn into_iter(self) -> Self::IntoIter {
        self.inner.indices.into_iter().step_by(self.step)
    }
}
trait ItemsVisitor: DoubleEndedIterator<Item = usize> + Sized {
    fn get_all<C: Chunks>(self, list: &mut List<C>, py: Python<'_>) -> VecPy {
        self.map(|idx| {
            let loc = idx.conv::<Index>().into_loc_mut(list);
            list.chunks.values().get_at(loc).clone_ref(py)
        })
        .collect()
    }
}
impl<T> ItemsVisitor for T where T: DoubleEndedIterator<Item = usize> {}

#[derive(Constructor)]
struct DelRange {
    kind: DelKind,
    len: usize,
}
/// Deletion of the items from `start` (included) to `stop` (excluded), both given by
/// [`Chunks::advance`](crate::chunks::Chunks::advance).\
/// `stop` is the first kept item, or the end sentinel: the chunk at `stop.pos` always keeps its last item,
/// so its max never changes.
enum DelKind {
    /// `start` and `stop` are in the same chunk, which keeps items after the range.
    InChunk(AtRange),
    /// The chunks of the range are removed, and the chunks of `start` and `stop` lose their part of it.
    BothCut(AtRange, Range<usize>, AtRange),
    /// `stop` starts a chunk, or is the end sentinel.
    LeftCut(AtRange, Range<usize>),
    /// `start` starts a chunk.
    RightCut(Range<usize>, AtRange),
    /// `start` starts a chunk, and `stop` starts a chunk or is the end sentinel.
    Whole(Range<usize>),
}

impl DelRange {
    /// Found from indices which must satisfy `start < stop <= len`, and not cover the whole list.\
    /// Only the chunks at both ends of the range are modified, the ones in between are removed at once.
    fn find_in(list: &mut List<impl Chunks>, idxs: SliceIdxs) -> Self {
        debug_assert!(0 < idxs.len && idxs.end <= list.len() && idxs.len < list.len());
        let bounds = Bounds::from_idx(list, idxs, idxs.len);
        let start_len = list.chunks.keys().len_at_pos(bounds.start.pos);
        let left = || At::new(bounds.start.pos, (bounds.start.idx..start_len).into());
        let right = || At::new(bounds.stop.pos, (0..bounds.stop.idx).into());
        let kind = match (
            bounds.start.pos == bounds.stop.pos,
            bounds.start.idx,
            bounds.stop.idx,
        ) {
            (true, ..) => DelKind::InChunk(At::new(
                bounds.start.pos,
                (bounds.start.idx..bounds.stop.idx).into(),
            )),
            (false, 0, 0) => DelKind::Whole((bounds.start.pos..bounds.stop.pos).into()),
            (false, 0, _) => DelKind::RightCut((bounds.start.pos..bounds.stop.pos).into(), right()),
            (false, _, 0) => {
                DelKind::LeftCut(left(), (bounds.start.pos + 1..bounds.stop.pos).into())
            }
            (false, _, _) => DelKind::BothCut(
                left(),
                (bounds.start.pos + 1..bounds.stop.pos).into(),
                right(),
            ),
        };
        DelRange::new(kind, idxs.len)
    }
    #[inline]
    fn apply_on(self, py: Python<'_>, list: &mut List<impl Chunks>) {
        match self.kind {
            DelKind::InChunk(range) => list.shrink(py, range),
            DelKind::BothCut(left, whole, right) => {
                list.remove_in_chunk(py, left);
                list.remove_in_chunk(py, right);
                list.drop_chunks(whole);
                list.expand(py, left.pos + 1);
                list.expand(py, left.pos);
            }
            DelKind::LeftCut(left, whole) => {
                list.remove_in_chunk(py, left);
                list.drop_chunks(whole);
                list.expand(py, left.pos);
            }
            DelKind::RightCut(whole, right) => {
                list.remove_in_chunk(py, right);
                list.drop_chunks(whole);
                list.expand(py, whole.start);
            }
            DelKind::Whole(whole) => list.drop_chunks(whole),
        }
        list.len -= self.len;
    }
}
/// Deletion of the `idxs.len` items of a slice with a step, in a single pass over the chunks they span,
/// each one compacted in place.
#[derive(Constructor, Debug)]
struct DelStepped {
    idxs: SliceIdxsWithStep,
    bounds: Bounds<Loc>,
    /// The chunks that lose items.
    touched: Range<usize>,
}
impl DelStepped {
    fn find_in(list: &mut List<impl Chunks>, idxs: SliceIdxsWithStep) -> Self {
        let bounds = Bounds::from_idx(list, *idxs, (idxs.len - 1) * idxs.step + 1);
        let touched =
            Range::from(bounds.start.pos..bounds.stop.pos + usize::from(bounds.stop.idx > 0));
        Self::new(idxs, bounds, touched)
    }
    fn apply_on(self, py: Python<'_>, list: &mut List<impl Chunks>) {
        list.len -= self.idxs.len;
        list.lengths.inner.clear();
        // `offset` is the index in the chunk of the next item to delete, carried over to the next chunk.
        self.touched
            .into_iter()
            .fold(self.bounds.start.idx, |offset, pos| {
                let len = list.chunks.len_at_pos(pos);
                let stop = if pos == self.bounds.stop.pos {
                    self.bounds.stop.idx
                } else {
                    len
                };
                let range = AtRange::new(pos, (offset.min(stop)..stop).into());
                let removed = list.chunks.remove_stepped_in_chunk(&range, self.idxs.step);
                (offset + removed * self.idxs.step).saturating_sub(len)
            });
        // From the right, so that removing or merging a chunk never shifts the ones left to fix.
        self.touched.into_iter().rev().for_each(|pos| {
            if list.chunks.keys()[pos].is_empty() {
                list.drop_chunks(pos);
            } else {
                list.refresh_max(py, pos);
                list.expand(py, pos);
            }
        });
    }
}

impl<C: Chunks> List<C> {
    fn fwd_extract<const TO_END: bool>(&mut self, py: Python<'_>, idxs: SliceIdxs) -> VecPy {
        let min = idxs.start.conv::<Index>().into_loc_mut(self);
        let idx = min.idx + idxs.len;
        let start_list = &self.chunks.values()[min.pos];
        match (start_list.len() >= idx, TO_END) {
            // Small slice optimization: start index and stop index are within the start list.
            (true, _) => start_list[min.idx..idx]
                .iter()
                .map(|x| x.clone_ref(py))
                .collect(),
            (false, true) => self.get_slice(py, min, self.chunks.last_chunk_loc()),
            (false, false) => {
                let max = idxs.end.conv::<Index>().into_loc_mut(self);
                self.get_slice(py, min, max)
            }
        }
    }
    /// The `idxs.count` items of a slice with a step, from the one at index `first`.\
    /// Only `first` is looked up: each next item is `idxs.step` items away from the previous one along `next`.
    fn get_stepped<const FWD: bool>(&mut self, py: Python<'_>, idxs: SliceIdxsWithStep) -> VecPy {
        let first = if FWD { idxs.start } else { idxs.end - 1 };
        let mut loc = first.conv::<Index>().into_loc_mut(self);
        let vals = self.chunks.values();
        let next = if FWD {
            ChunksByVal::advance
        } else {
            ChunksByVal::retreat
        };
        iter::once(loc)
            .chain((1..idxs.len).map(move |_| {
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
            .chain(vals[max.pos][..max.idx].iter())
            .map(|x| x.clone_ref(py))
            .collect()
    }
}
impl ChunksByVal {
    /// Location of the item `count` items after `from`, found by walking the chunks from `from.pos`.\
    /// Is `len_to_loc()` if it is past the last item, and never has `idx == len` otherwise.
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
            .unwrap_or_else(|| self.len_to_loc())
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
