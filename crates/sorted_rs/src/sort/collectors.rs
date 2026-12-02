use crate::{
    bisect::bisect, bounds::Loc, chunks::Chunks, inner::InnerList, item::Item,
    sort::sorted::SortedVec,
};

use pyo3::{basic::CompareOp, prelude::*};
use pyo3_ext::prelude::PyAnyExtMethods;
use std::iter::RepeatN;
use std_tools::prelude::TryIterator;

pub(crate) trait IntoChunked<T> {
    fn into_chunked(self) -> Chunked<Self>
    where
        Self: Sized + ExactSizeIterator<Item = T>,
    {
        Chunked(self)
    }
}
impl<T, I: ExactSizeIterator<Item = T>> IntoChunked<T> for I {}

pub(crate) struct Chunked<I>(I);
impl<I: ExactSizeIterator> Chunked<I> {
    pub fn extend_into<C: Chunks<Item = I::Item>>(
        mut self,
        py: Python<'_>,
        list: &mut InnerList<C>,
    ) {
        self.chunk_lens(list)
            .map(|len| self.0.by_ref().take(len).collect::<C::IntoChunk>())
            .for_each(|chunk| list.push_chunk(py, chunk));
    }
    fn chunk_lens(&self, list: &mut InnerList<impl Chunks>) -> RepeatN<usize> {
        debug_assert!(list.is_empty());
        let length = self.0.len();
        let load = *list.load;
        list.len = length;
        std::iter::repeat_n(load, length.div_ceil(load))
    }
}
impl<T, I: ExactSizeIterator<Item = PyResult<T>>> Chunked<I> {
    pub fn try_extend_into<C: Chunks<Item = T>>(
        mut self,
        py: Python<'_>,
        list: &mut InnerList<C>,
    ) -> PyResult<()> {
        self.chunk_lens(list)
            .map(|len| {
                self.0
                    .by_ref()
                    .take(len)
                    .try_collect_with_size_hint_capacity::<PyResult<C::IntoChunk>>()
            })
            .try_for_each(|chunk| {
                list.push_chunk(py, chunk?);
                Ok(())
            })
    }
}

/// Where the items of a sorted batch go in a list: one location per item, in the same order.\
/// Computed without modifying the list, then applied from the last sublist to the first,
/// so splitting a sublist never shifts the ones left to fill.
pub(super) struct Batch<C: Chunks> {
    items: SortedVec<C::Item>,
    idxs: Vec<Loc>,
}
impl<C: Chunks> Batch<C> {
    pub fn new(items: SortedVec<C::Item>) -> Self {
        let idxs = Vec::with_capacity(items.len());
        Self { items, idxs }
    }
    pub fn extend_into(mut self, py: Python<'_>, list: &mut InnerList<C>) -> PyResult<()> {
        let capacity = self.items.len();
        let mut chunk = self
            .items
            .into_iter()
            .map(|item| {
                let key = item.key();
                let loc = self.idxs.last().copied().unwrap_or_default();
                let last = list.maxes.len() - 1;
                let pos = if loc.pos == last
                    || key.rich_compare_bool(list.maxes[loc.pos].bind(key.py()), CompareOp::Lt)?
                {
                    loc.pos
                } else {
                    bisect::<false>(&list.maxes[loc.pos + 1..last], key)? + loc.pos + 1
                };
                let low = if pos == loc.pos { loc.idx } else { 0 };
                let idx = bisect::<false>(&list.chunks.keys()[pos][low..], key)?;
                self.idxs.push(Loc::new(pos, low + idx));
                PyResult::Ok(item)
            })
            .try_collect_with_capacity::<PyResult<C::IntoChunk>>(capacity)?;
        list.len += self.idxs.len();
        self.idxs
            .chunk_by(|a, b| a.pos == b.pos)
            .rev()
            .for_each(|run| {
                list.chunks.drain_from(&mut chunk, run);
                list.refresh_max(py, run[0].pos);
                list.expand(py, run[0].pos);
            });
        Ok(())
    }
}
impl<C: Chunks> InnerList<C> {
    fn push_chunk(&mut self, py: Python<'_>, chunk: C::IntoChunk) {
        let max = self.chunks.push_chunk(py, chunk);
        self.maxes.push(max);
    }
}
