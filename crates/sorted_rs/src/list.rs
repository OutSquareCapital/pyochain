use crate::{
    bisect::{Bisect, BisectRes},
    bounds::{At, Bounds, Index, Loc, LocIdx},
    chunks::Chunks,
    errors,
    extend::IntoList,
    get_item::Getter,
    item::{Item, ItemRef},
    iter::builder::RawRangeIdxs,
    lengths::Lengths,
    load::Load,
    maxes::Maxes,
    repeat::Repeated,
    search::Search,
    types::{IndexOut, IntoIndex, SeqOrAny},
};
use derive_new::new;
use pyo3::{BoundObject, basic::CompareOp, prelude::*, types::PyNotImplemented};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use std_tools::prelude::*;
use tap::prelude::*;
#[derive(new)]
pub struct RawList<C: Chunks> {
    #[new(default)]
    pub(super) chunks: C,
    #[new(default)]
    pub(super) maxes: Maxes,
    /// Equivalent to `idx` and `offset` attributes in the original `sortedcontainers` implementation.
    #[new(default)]
    pub(super) lengths: Lengths,
    #[new(default)]
    pub(super) load: Load,
}
impl<C: Chunks> RawList<C> {
    /// Duplicates the sublists, the maxes, the lengths index and the load.
    #[must_use]
    pub fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            chunks: self.chunks.clone_ref(py),
            maxes: self.maxes.clone_ref(py),
            lengths: self.lengths.clone(),
            load: self.load,
        }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.lengths.inner.is_empty()
    }
    pub fn append(&mut self, py: Python<'_>, item: C::Item) -> PyResult<()> {
        match self.try_bisect_right(&item.as_key()).transpose()? {
            None => {
                self.maxes.push(item.as_key().as_unbound().clone_ref(py));
                self.chunks.push_new_chunk(item);
                self.build_lengths(0);
            }
            Some(Bisect::MaxesLen(pos)) => self.push_in_chunk(py, pos, item),
            Some(Bisect::AtLoc(loc)) => self.insert_in_chunk(py, loc, item),
        }
        Ok(())
    }
    pub fn bisect_by_key<const LEFT: bool>(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        Bisect::try_new::<LEFT>(self, value)
            .transpose()?
            .map_or_default(|x| x.by_key(self))
            .pipe(Ok)
    }
    #[inline(always)]
    pub(super) fn build_lengths(&mut self, pos: usize) {
        self.lengths.build(self.chunks.values(), pos);
    }
    #[inline(always)]
    pub(super) fn try_bisect_left(&self, value: &Bound<'_, PyAny>) -> BisectRes {
        Bisect::try_new::<true>(self, value)
    }
    #[inline(always)]
    pub(super) fn try_bisect_right(&self, value: &Bound<'_, PyAny>) -> BisectRes {
        Bisect::try_new::<false>(self, value)
    }
    pub fn find(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<Option<Loc>> {
        self.search(key, value)?
            .and_then(|search| search.matches(&self.chunks).next())
            .transpose()
    }
    pub fn count(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.search(key, value)?
            .map_or(Ok(0), |search| search.count(self))
    }
    pub fn index(
        &self,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        (start, stop): RawRangeIdxs,
    ) -> PyResult<usize> {
        let indices = Bounds::new(start, stop)
            .try_normalize(self)
            .ok_or_else(|| errors::not_in_list(value))?;
        self.search(key, value)?
            .map_or(Ok(None), |search| search.index(self, indices))?
            .ok_or_else(|| errors::not_in_list(value))
    }
    /// `None` if no key of the list is greater or equal to `key`.
    fn search<'a, 'py>(
        &self,
        key: &'a Bound<'py, PyAny>,
        value: &'a Bound<'py, PyAny>,
    ) -> PyResult<Option<Search<'a, 'py, C>>> {
        match self.try_bisect_left(key).transpose()? {
            None | Some(Bisect::MaxesLen(_)) => Ok(None),
            Some(Bisect::AtLoc(loc)) => Ok(Some(Search::new(loc, key, value))),
        }
    }
    #[inline]
    pub fn contains(&self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.find(key, value).map(|x| x.is_some())
    }
    pub fn discard(&mut self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match self.find(key, value) {
            Ok(Some(loc)) => {
                self.shrink(value.py(), loc);
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        }
    }
    pub fn remove(&mut self, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.find(key, value)?
            .map(|loc| self.shrink(value.py(), loc))
            .ok_or_else(|| errors::not_in_list(value))
    }
    pub fn set_item(&mut self, py: Python<'_>, index: isize, item: C::Item) -> PyResult<()> {
        self.del_item(py, index)?;
        self.append(py, item)
    }
    #[inline]
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.maxes.clear();
        self.lengths.inner.clear();
        self.lengths.offset = 0;
    }
    #[inline]
    pub(crate) fn take_chunks(&mut self) -> C {
        std::mem::take(&mut self.chunks).tap(|_| self.clear())
    }
    #[inline]
    pub fn cmp<'py>(&self, other: SeqOrAny<'py>, op: CompareOp) -> PyCmpOut<'py, bool> {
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
                        .map_or_else(|| Ok(op.as_fn::<usize>()(&self.len(), &seq.len()?)), Ok),
                }
            })
            .map_right(|_| PyNotImplemented::get(py).into_bound().pipe(Ok))
            .factor_err()
    }
    pub fn get_item_or_slice<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        Getter::new(index).get_from_list(self)
    }
    pub fn reset(&mut self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = load.py();
        let items = self
            .chunks
            .iter()
            .map(|item| item.clone_ref(py))
            .collect::<IntoList<C>>();
        self.load = load.try_into()?;
        self.clear();
        items.extend_into(py, self)
    }
    pub(crate) fn del_item(&mut self, py: Python<'_>, index: isize) -> PyResult<()> {
        Index::try_into_loc(self, index)
            .ok_or_else(errors::out_of_range)
            .map(|loc| self.shrink(py, loc))
    }
    pub fn imul(&mut self, num: Bound<'_, PyAny>) -> PyResult<()> {
        let py = num.py();
        *self = num.try_conv::<Repeated>()?.extend_into(py, self)?;
        Ok(())
    }
    pub fn mul(&self, num: Bound<'_, PyAny>) -> PyResult<Self> {
        let py = num.py();
        num.try_conv::<Repeated>()?.extend_into(py, self)
    }
    pub fn pop<'py>(&mut self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let loc = Index::try_into_loc(self, index).ok_or_else(errors::out_of_range)?;
        let val = self.chunks.values().get_at(loc).clone_ref(py);
        self.shrink(py, loc);
        Ok(val.into_bound(py))
    }
    #[inline]
    pub(super) fn remove_in_chunk(&mut self, py: Python<'_>, at: At<impl LocIdx>) {
        let tail = at.idx.end() == self.chunks.len_at_pos(at.pos);
        self.chunks.remove_in_chunk(at);
        if tail {
            self.refresh_max(py, at.pos);
        }
    }
    pub(super) fn insert_in_chunk(&mut self, py: Python<'_>, loc: Loc, item: C::Item) {
        self.chunks.insert_in_chunk(loc, item);
        self.expand(py, loc.pos);
    }
    pub(super) fn push_in_chunk(&mut self, py: Python<'_>, pos: usize, item: C::Item) {
        self.maxes[pos] = item.as_key().as_unbound().clone_ref(py);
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
    /// Removes the chunks of `span`, which changes the number of chunks: `lengths` is repaired from the first one.
    pub(super) fn drop_chunks(&mut self, span: impl LocIdx) {
        self.remove_chunks(span);
        self.build_lengths(span.end() - span.count());
    }
    /// [`drop_chunks`](Self::drop_chunks) without repairing `lengths`.
    pub(super) fn remove_chunks(&mut self, span: impl LocIdx) {
        self.chunks.remove_chunks(span);
        span.remove_in(&mut self.maxes);
    }
    #[inline(always)]
    pub(super) fn refresh_max(&mut self, py: Python<'_>, pos: usize) {
        self.maxes[pos] = self.chunks.keys()[pos].last().clone_ref(py);
    }
    pub(super) fn get_item<'py>(&self, py: Python<'py>, index: isize) -> Option<Bound<'py, PyAny>> {
        let loc = Index::try_into_loc(self, index)?;
        self.chunks
            .values()
            .get_at(loc)
            .clone_ref(py)
            .into_bound(py)
            .pipe(Some)
    }
}
