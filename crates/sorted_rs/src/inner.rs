use crate::{
    bisect::{Bisect, bisect},
    bounds::{At, Index, Loc, LocIdx},
    chunks::Chunks,
    errors,
    item::Item,
    lengths::Lengths,
    load::Load,
    maxes::Maxes,
    traits::BisectRes,
    types::SeqOrAny,
};
use derive_new::new;
use pyo3::{BoundObject, basic::CompareOp, prelude::*, types::PyNotImplemented};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use std_tools::prelude::*;
use tap::prelude::*;
#[derive(Default, new)]
pub struct InnerList<C: Chunks> {
    pub(super) chunks: C,
    pub(super) maxes: Maxes,
    /// Equivalent to `idx` and `offset` attributes in the original `sortedcontainers` implementation.
    #[new(default)]
    pub(super) lengths: Lengths,
    pub(super) len: usize,
    pub(super) load: Load,
}
impl<C: Chunks> InnerList<C> {
    /// Duplicates the sublists, the maxes, the length and the load.\
    /// The lengths index is only a cache, and is rebuilt on demand.
    pub(super) fn clone_ref(&self, py: Python<'_>) -> Self {
        Self::new(
            self.chunks.clone_ref(py),
            self.maxes.clone_ref(py),
            self.len,
            self.load,
        )
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.maxes.clear();
        self.lengths.inner.clear();
        self.len = 0;
        self.lengths.offset = 0;
    }
    pub fn eq<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Eq)
    }
    pub fn ne<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Ne)
    }
    pub fn lt<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Lt)
    }
    pub fn gt<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Gt)
    }
    pub fn le<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Le)
    }
    pub fn ge<'py>(&self, other: SeqOrAny<'py>) -> PyCmpOut<'py, bool> {
        self.inner_cmp(other, CompareOp::Ge)
    }
    pub fn bisect_by_key<const LEFT: bool>(&mut self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.try_bisect::<LEFT>(value)?.by_key(self).pipe(Ok)
    }
    pub(crate) fn del_item(&mut self, py: Python<'_>, index: isize) -> PyResult<()> {
        Index::try_into_loc(self, index)
            .map(|loc| self.delete(py, loc))
            .ok_or_else(errors::out_of_range)
    }
    pub fn pop<'py>(&mut self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let loc = Index::try_into_loc(self, index).ok_or_else(errors::out_of_range)?;
        let val = self.chunks.values().get_at(loc).clone_ref(py);
        self.delete(py, loc);
        Ok(val.into_bound(py))
    }
    pub fn delete(&mut self, py: Python<'_>, loc: Loc) {
        self.len -= 1;
        self.shrink(py, loc);
    }
    pub(super) fn append_item(&mut self, py: Python<'_>, item: C::Item) -> PyResult<()> {
        self.try_bisect_right(item.key())?.append(py, self, item);
        self.len += 1;
        Ok(())
    }
    pub(super) fn insert_in_chunk(&mut self, py: Python<'_>, loc: Loc, item: C::Item) {
        self.chunks.insert_in_chunk(loc, item);
        self.expand(py, loc.pos);
    }
    #[inline]
    pub(super) fn remove_in_chunk(&mut self, py: Python<'_>, at: At<impl LocIdx>) {
        let tail = at.idx.end() == self.chunks.len_at_pos(at.pos);
        self.chunks.remove_in_chunk(at);
        if tail {
            self.refresh_max(py, at.pos);
        }
    }
    pub(super) fn push_in_chunk(&mut self, py: Python<'_>, pos: usize, item: C::Item) {
        self.maxes[pos] = item.key().clone().unbind();
        self.chunks.push_in_chunk(pos, item);
        self.expand(py, pos);
    }
    #[inline]
    pub(super) fn shrink(&mut self, py: Python<'_>, at: At<impl LocIdx>) {
        if at.idx.count() == self.chunks.len_at_pos(at.pos) {
            self.drop_chunks(at.pos);
        } else {
            self.remove_in_chunk(py, at);
            self.expand(py, at.pos);
        }
    }
    /// Removes the chunks of `span`, which changes the number of chunks: `lengths` is cleared.
    pub(super) fn drop_chunks(&mut self, span: impl LocIdx) {
        self.chunks.remove_chunks(span);
        span.remove_in(&mut self.maxes);
        self.lengths.inner.clear();
    }
    #[inline]
    pub(super) fn refresh_max(&mut self, py: Python<'_>, pos: usize) {
        self.maxes[pos] = self.chunks.keys()[pos].last().clone_ref(py);
    }
    pub(super) fn get_item<'py>(
        &mut self,
        py: Python<'py>,
        index: isize,
    ) -> Option<Bound<'py, PyAny>> {
        let loc = Index::try_into_loc(self, index)?;
        self.chunks
            .values()
            .get_at(loc)
            .clone_ref(py)
            .into_bound(py)
            .pipe(Some)
    }
    pub(super) fn may_build(&mut self) {
        if self.lengths.is_not_built() {
            self.lengths.build(self.chunks.values());
        }
    }

    /// Location of `key`, the item following the one at `Loc` in a sorted batch.\
    /// Only compares from `Loc`, since `key` can't go before it.
    /// Stays valid if the previous item was already inserted at `Loc`, and its sublist split.\
    /// Uses `bisect_right` semantics like `append`: a key equal to a max goes into the next sublist,
    /// and a key greater than every max goes into the last one.
    pub(super) fn next_sorted(&self, loc: Loc, key: &Bound<'_, PyAny>) -> PyResult<Loc> {
        let last = self.maxes.len() - 1;
        let pos = if loc.pos == last
            || key.rich_compare_bool(self.maxes[loc.pos].bind(key.py()), CompareOp::Lt)?
        {
            loc.pos
        } else {
            bisect::<false>(&self.maxes[loc.pos + 1..last], key)? + loc.pos + 1
        };
        let low = if pos == loc.pos { loc.idx } else { 0 };
        let idx = bisect::<false>(&self.chunks.keys()[pos][low..], key)?;
        Ok(Loc::new(pos, low + idx))
    }
    pub(super) fn push_chunk(&mut self, py: Python<'_>, chunk: C::IntoChunk) {
        let max = self.chunks.push_chunk(py, chunk);
        self.maxes.push(max);
    }
    #[inline(always)]
    pub(super) fn try_bisect<const LEFT: bool>(&self, value: &Bound<'_, PyAny>) -> BisectRes {
        Bisect::new::<LEFT, C>(self, value)
    }
    #[inline(always)]
    pub(super) fn try_bisect_left(&self, value: &Bound<'_, PyAny>) -> BisectRes {
        self.try_bisect::<true>(value)
    }
    #[inline(always)]
    pub(super) fn try_bisect_right(&self, value: &Bound<'_, PyAny>) -> BisectRes {
        self.try_bisect::<false>(value)
    }
    #[inline]
    fn inner_cmp<'py>(&self, other: SeqOrAny<'py>, op: CompareOp) -> PyCmpOut<'py, bool> {
        let py = other.py();
        other
            .map_left(|seq| {
                let mut it = self
                    .chunks
                    .values()
                    .iter()
                    .map(|a| a.bind(py))
                    .zip(seq.iter_py());
                match (op, self.len() == seq.len()?) {
                    (CompareOp::Eq, true) => it.try_all(|(a, b)| a.eq(b?)),
                    (CompareOp::Eq, false) => Ok(false),
                    (CompareOp::Ne, true) => it.try_any(|(a, b)| a.ne(b?)),
                    (CompareOp::Ne, false) => Ok(true),
                    (op, _) => it
                        .try_find_map(|(a, b)| {
                            let b = b?;
                            if a.ne(&b)? {
                                a.rich_compare_bool(&b, op).map(Some)
                            } else {
                                Ok(None)
                            }
                        })?
                        .map_or_else(|| Ok(op.as_fn::<usize>()(&self.len, &seq.len()?)), Ok),
                }
            })
            .map_right(|_| PyNotImplemented::get(py).into_bound().pipe(Ok))
            .factor_err()
    }
}
