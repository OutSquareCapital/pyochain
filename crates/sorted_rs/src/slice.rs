use std::hint::unreachable_unchecked;

use derive_more::{Constructor, Deref};
use pyo3::{prelude::*, types::PySlice};
use std_tools::prelude::TryIterator;
use tap::prelude::*;

use crate::{
    bounds::{Bounds, Loc},
    chunks::{Chunk, ChunksMethods},
    inner::InnerList,
    item::ItemRef,
    ops,
    sort::IntoChunked,
    traits::ListsMethods,
    types::VecPy,
};

#[derive(Clone, Copy)]
pub(super) enum Slice {
    Forward(Forward),
    ForwardStep(SliceIdxsWithStep),
    Backward(SliceIdxs),
    BackwardStep(SliceIdxsWithStep),
    /// Negative step with nothing to iterate (mirrors Python's `range`, which is empty when `start <= stop` for a negative step).
    NoOp,
}
impl Slice {
    pub fn try_new(slice: &Bound<'_, PySlice>, ref_len: usize) -> PyResult<Self> {
        let i = slice.indices(ref_len.cast_signed())?;
        let step = i.step.into();
        let indices = i.conv::<Bounds<usize>>();
        let idxs = SliceIdxs::new(indices, ref_len);
        debug_assert!(indices.stop <= ref_len);
        match step {
            // SAFETY: Constructors guarantee that `step` is not zero (slice.indices raises `ValueError` on `step == 0`).
            ops::Nb::Zero => unsafe { unreachable_unchecked() },
            _ if indices.start >= indices.stop => Self::NoOp,
            ops::Nb::One => Self::Forward(idxs.into_fwd()),
            ops::Nb::GTOne(s) => Self::ForwardStep(idxs.with_step(s)),
            ops::Nb::MinusOne => Self::Backward(idxs),
            ops::Nb::LTMinusOne(s) => Self::BackwardStep(idxs.with_step(s.unsigned_abs())),
        }
        .pipe(Ok)
    }
    pub fn extract_from(self, py: Python<'_>, list: &mut impl ListsMethods) -> VecPy {
        match self {
            Self::NoOp => Vec::new(),
            Self::Forward(fwd) => fwd.extract(py, list),
            Self::ForwardStep(idxs) => idxs.into_iter().step_by(idxs.step).get_all(list, py),
            Self::Backward(idxs) => idxs.into_fwd().extract(py, list).tap_mut(|r| r.reverse()),
            Self::BackwardStep(idxs) => idxs.into_iter().rev().step_by(idxs.step).get_all(list, py),
        }
    }
    pub fn delete_from<T: ListsMethods>(self, py: Python<'_>, list: &mut T) {
        use Forward as F;
        match self {
            Self::NoOp => {}
            Self::Forward(F::Full) => list.clear(),
            Self::Forward(F::SmallToAdjust(idxs)) => idxs.fwd_del_small::<_, true>(py, list),
            Self::Forward(F::Small(idxs)) => idxs.fwd_del_small::<_, false>(py, list),
            Self::Backward(idxs) | Self::Forward(F::ToEnd(idxs) | F::Partial(idxs)) => {
                idxs.into_iter().rev().del_all(list, py);
            }
            Self::ForwardStep(idxs) => idxs.into_iter().step_by(idxs.step).rev().del_all(list, py),
            Self::BackwardStep(idxs) => idxs.into_iter().rev().step_by(idxs.step).del_all(list, py),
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
#[derive(Constructor, Clone, Copy, Deref)]
pub(super) struct SliceIdxs {
    #[deref]
    indices: Bounds<usize>,
    /// Length of the referenced sequence.
    ref_len: usize,
}
impl SliceIdxs {
    fn with_step(self, step: usize) -> SliceIdxsWithStep {
        SliceIdxsWithStep::new(self, step)
    }
    const fn into_fwd(self) -> Forward {
        let to_end = self.indices.stop == self.ref_len;
        let is_small = self.ref_len <= 8 * (self.indices.stop - self.indices.start);
        match (to_end, is_small) {
            (true, _) if self.indices.start == 0 => Forward::Full,
            (true, true) => Forward::Small(self),
            (true, false) => Forward::ToEnd(self),
            (false, true) => Forward::SmallToAdjust(self),
            (false, false) => Forward::Partial(self),
        }
    }
    fn fwd_del_small<T: ListsMethods, const NEED_ADJUST: bool>(
        &self,
        py: Python<'_>,
        list: &mut T,
    ) {
        // .filter change the size hint and this has a pretty big impact on performance, pre-allocating solves it.
        let capacity = self.ref_len - (self.stop - self.start);
        list.chunks
            .keys()
            .iter_chunks()
            .enumerate()
            .flat_map(|(pos, chunk)| (0..chunk.len()).map(move |idx| Loc::new(pos, idx)))
            .enumerate()
            .filter(|&(i, _)| i < self.start || (NEED_ADJUST && i >= self.stop))
            .map(|(_, loc)| list.chunks.loc_item(loc).owned(py))
            .collect_with_capacity::<Vec<_>>(capacity)
            .tap(|_| list.clear())
            .into_iter()
            .into_chunked()
            .extend_into::<T::Chunks>(py, list);
    }
    fn fwd_extract<const TO_END: bool>(
        &self,
        py: Python<'_>,
        list: &mut impl ListsMethods,
    ) -> VecPy {
        let min = list.set_pos_usize(self.start);
        let mut max = Loc::with_idx(min.idx + (self.stop - self.start));
        let start_list = &list.chunks.values()[min.pos];
        match (start_list.len() >= max.idx, TO_END) {
            // Small slice optimization: start index and stop index are within the start list.
            (true, _) => start_list[min.idx..max.idx]
                .iter()
                .map(|x| x.clone_ref(py))
                .collect(),
            (false, true) => get_slice(py, list.chunks.values(), min, list.last_chunk_loc()),
            (false, false) => {
                max = list.set_pos_usize(self.stop);
                get_slice(py, list.chunks.values(), min, max)
            }
        }
    }
}
fn get_slice(py: Python<'_>, lists: &[Chunk], min: Loc, max: Loc) -> VecPy {
    lists[min.pos][min.idx..]
        .iter()
        .chain(lists[min.pos + 1..max.pos].iter().flatten())
        .chain(lists[max.pos][0..max.idx].iter())
        .map(|x| x.clone_ref(py))
        .collect()
}

#[derive(Clone, Copy)]
pub(super) enum Forward {
    /// Whole slice optimization: start to stop slices the whole sorted list.
    Full,
    Partial(SliceIdxs),
    ToEnd(SliceIdxs),
    Small(SliceIdxs),
    SmallToAdjust(SliceIdxs),
}
impl Forward {
    fn extract(self, py: Python<'_>, list: &mut impl ListsMethods) -> VecPy {
        match self {
            Self::Full => list.chunks.values().iter_owned(py).collect::<Vec<_>>(),
            Self::Partial(idxs) | Self::SmallToAdjust(idxs) => idxs.fwd_extract::<false>(py, list),
            Self::ToEnd(idxs) | Self::Small(idxs) => idxs.fwd_extract::<true>(py, list),
        }
    }
}
#[derive(Constructor, Clone, Copy, Deref)]
pub(super) struct SliceIdxsWithStep {
    #[deref]
    inner: SliceIdxs,
    step: usize,
}

trait ItemsVisitor: DoubleEndedIterator<Item = usize> + Sized {
    fn del_all<L: ListsMethods>(self, list: &mut L, py: Python<'_>) {
        self.for_each(|idx| {
            let loc = list.set_pos_usize(idx);
            list.delete(py, loc);
        });
    }
    fn get_all<C: ChunksMethods>(self, list: &mut InnerList<C>, py: Python<'_>) -> VecPy {
        self.map(|idx| {
            let loc = list.set_pos_usize(idx);
            list.chunks.values().get_at(loc).clone_ref(py)
        })
        .collect()
    }
}
impl<T> ItemsVisitor for T where T: DoubleEndedIterator<Item = usize> {}
