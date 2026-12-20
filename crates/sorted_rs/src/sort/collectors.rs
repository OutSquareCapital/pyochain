use crate::{bounds::Loc, chunks::Chunks, list::RawList};

use derive_more::Constructor;
use pyo3::prelude::*;
use std::iter::RepeatN;
use std_tools::prelude::TryIterator;
use tap::Pipe;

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
    pub fn extend_into<C: Chunks<Item = I::Item>>(mut self, py: Python<'_>, list: &mut RawList<C>) {
        self.chunk_lens(list)
            .map(|len| self.0.by_ref().take(len).collect::<C::IntoChunk>())
            .for_each(|chunk| list.push_chunk(py, chunk));
        list.build_lengths(0);
    }
    fn chunk_lens(&self, list: &mut RawList<impl Chunks>) -> RepeatN<usize> {
        debug_assert!(list.is_empty());
        let load = *list.load;
        std::iter::repeat_n(load, self.0.len().div_ceil(load))
    }
}
impl<T, I: ExactSizeIterator<Item = PyResult<T>>> Chunked<I> {
    pub fn try_extend_into<C: Chunks<Item = T>>(
        mut self,
        py: Python<'_>,
        list: &mut RawList<C>,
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
            .map(|()| list.build_lengths(0))
    }
}

/// Where the items of a sorted batch go in a list: one location per item, in the same order.\
/// Computed without modifying the list, then applied from the last sublist to the first,
/// so splitting a sublist never shifts the ones left to fill.\
/// The lengths index is repaired once, from the first sublist that was split.
#[derive(Constructor)]
pub(crate) struct Batch<C: Chunks> {
    chunk: C::IntoChunk,
    idxs: Vec<Loc>,
}
impl<C: Chunks> Batch<C> {
    pub(crate) fn extend_into(mut self, py: Python<'_>, list: &mut RawList<C>) {
        let first_split =
            self.idxs
                .chunk_by(|a, b| a.pos == b.pos)
                .rev()
                .fold(None, |first_split, run| {
                    let pos = run[0].pos;
                    if list.chunks.len_at_pos(pos) + run.len() > list.load.max_size() {
                        let count = list.chunks.drain_split(&mut self.chunk, run, *list.load);
                        list.chunks.keys()[pos..pos + count]
                            .iter()
                            .map(|chunk| chunk.last().clone_ref(py))
                            .pipe(|new| list.maxes.splice(pos..=pos, new));
                        Some(pos)
                    } else {
                        list.chunks.drain_from(&mut self.chunk, run);
                        list.refresh_max(py, pos);
                        list.grow(pos);
                        first_split
                    }
                });
        if let Some(pos) = first_split {
            list.build_lengths(pos);
        }
    }
}
impl<C: Chunks> RawList<C> {
    fn push_chunk(&mut self, py: Python<'_>, chunk: C::IntoChunk) {
        let max = self.chunks.push_chunk(py, chunk);
        self.maxes.push(max);
    }
}
