use crate::{
    IntoList,
    bisect::{Bisect, BisectRes},
    bounds::{At, Bounds, Index, Loc, LocIdx},
    chunks::Chunks,
    errors,
    get_item::Getter,
    item::{Item, KeyFunc},
    iter::builder::RawRangeIdxs,
    lengths::Lengths,
    load::Load,
    maxes::Maxes,
    repeat::Repeated,
    search::Search,
    types::{IndexOut, IntoIndex, SeqOrAny},
};
use derive_new::new;
use itertools::Itertools;
use pyo3::{BoundObject, basic::CompareOp, prelude::*, types::PyNotImplemented};
use pyo3_ext::{prelude::*, types::PyCmpOut};
use std::borrow::Borrow;
use std_tools::prelude::*;
use tap::prelude::*;
#[derive(new)]
pub struct List<C: Chunks> {
    pub(super) chunks: C,
    #[new(default)]
    pub(super) maxes: Maxes,
    /// Equivalent to `idx` and `offset` attributes in the original `sortedcontainers` implementation.
    #[new(default)]
    pub(super) lengths: Lengths,
    #[new(default)]
    pub(super) load: Load,
}
impl<C: Chunks + Default> Default for List<C> {
    fn default() -> Self {
        Self::new(C::default())
    }
}
impl<C: Chunks> AsRef<Self> for List<C> {
    #[inline(always)]
    fn as_ref(&self) -> &Self {
        self
    }
}
impl<C: Chunks> AsMut<Self> for List<C> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}
impl<C: Chunks> List<C> {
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
    pub fn append(&mut self, value: Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let item = self.chunks.func().val_to_item(value)?;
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
    /// Equivalent to `bisect_ky_key` if the collection is sorted **by value**.\
    /// If the collection is sorted **by key**, *value* is first transformed by the *key* function before the bisect operation.
    #[inline]
    pub fn bisect<const LEFT: bool>(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.chunks
            .func()
            .call_on(value)?
            .borrow()
            .pipe(|x| self.bisect_by_key::<LEFT>(x))
    }
    pub fn bisect_by_key<const LEFT: bool>(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        Bisect::try_new::<LEFT>(self, value)
            .transpose()?
            .map(|x| x.by_key(self))
            .unwrap_or_default()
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
    pub fn find(&self, value: &Bound<'_, PyAny>) -> PyResult<Option<Loc>> {
        self.search(value)?
            .and_then(|search| search.matches(&self.chunks).next())
            .transpose()
    }
    pub fn count(&self, value: &Bound<'_, PyAny>) -> PyResult<usize> {
        self.search(value)?
            .map_or(Ok(0), |search| search.count(self))
    }
    pub fn index(&self, value: &Bound<'_, PyAny>, (start, stop): RawRangeIdxs) -> PyResult<usize> {
        let indices = Bounds::new(start, stop)
            .try_normalize(self)
            .ok_or_else(|| errors::not_in_list(value))?;
        self.search(value)?
            .map_or(Ok(None), |search| search.index(self, indices))?
            .ok_or_else(|| errors::not_in_list(value))
    }
    /// `None` if no key of the list is greater or equal to the key of `value`.
    fn search<'a, 'py>(
        &self,
        value: &'a Bound<'py, PyAny>,
    ) -> PyResult<Option<Search<'a, 'py, C>>> {
        let key = self.chunks.func().call_on(value)?;
        match self.try_bisect_left(key.borrow()).transpose()? {
            None | Some(Bisect::MaxesLen(_)) => Ok(None),
            Some(Bisect::AtLoc(loc)) => Ok(Some(Search::new(loc, key, value))),
        }
    }
    #[inline]
    pub fn contains(&self, value: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.find(value).map(|x| x.is_some())
    }
    pub fn discard(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match self.find(value) {
            Ok(Some(loc)) => {
                self.shrink(value.py(), loc);
                Ok(())
            }
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        }
    }
    pub fn remove(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.find(value)?
            .map(|loc| self.shrink(value.py(), loc))
            .ok_or_else(|| errors::not_in_list(value))
    }
    pub fn set_item(&mut self, index: isize, value: Bound<'_, PyAny>) -> PyResult<()> {
        self.del_item(value.py(), index)?;
        self.append(value)
    }
    #[inline]
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.maxes.clear();
        self.build_lengths(0);
    }
    pub fn concat(&self, py: Python<'_>, other: IntoList) -> PyResult<Self> {
        other.concat_into(py, self)
    }
    pub fn extend(&mut self, py: Python<'_>, values: IntoList) -> PyResult<()> {
        values.extend_into(py, self)
    }
    pub fn get_item_or_slice<'py>(&self, index: IntoIndex<'py>) -> PyResult<IndexOut<'py>> {
        Getter::new(index).get_from_list(self)
    }
    pub fn del_item_or_slice(&mut self, index: IntoIndex<'_>) -> PyResult<()> {
        Getter::new(index).del_from_list(self)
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
    pub fn reset(&mut self, load: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = load.py();
        let values = self.chunks.values().iter_owned(py).collect_vec();
        self.load = load.try_into()?;
        self.clear();
        values.conv::<IntoList>().extend_into(py, self)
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
                        .map_or_else(|| Ok(op.as_fn::<usize>()(&self.len(), &seq.len()?)), Ok),
                }
            })
            .map_right(|_| PyNotImplemented::get(py).into_bound().pipe(Ok))
            .factor_err()
    }
}
