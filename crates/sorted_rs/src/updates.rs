use pyo3::prelude::*;

use crate::{chunks::Chunks, lengths::Lengths, list::RawList};
impl<C: Chunks> RawList<C> {
    #[inline]
    pub(super) fn expand(&mut self, py: Python<'_>, pos: usize) {
        match self.reshape(py, pos) {
            Some(first) => self.build_lengths(first),
            None => self.grow(pos),
        }
    }
    /// Merges the chunk at `pos` with its neighbor, or splits it, without repairing `lengths`.\
    /// Returns the first chunk from which the number of chunks changed, if it did.
    pub(super) fn reshape(&mut self, py: Python<'_>, pos: usize) -> Option<usize> {
        if self.must_merge_at(pos) && self.chunks.len() > 1 {
            let pos = pos.saturating_sub(1);
            self.chunks.join_next(pos);
            self.maxes[pos] = self.maxes.remove(pos + 1);
            if self.must_split_at(pos) {
                self.split(py, pos);
            }
            Some(pos)
        } else {
            self.must_split_at(pos).then(|| {
                let mut at = pos;
                while self.must_split_at(at) {
                    self.split(py, at);
                    at += 1;
                }
                pos
            })
        }
    }
    /// Repairs `lengths` after the length of the chunk at `pos` changed, but not the number of chunks:
    /// only its leaf, which still holds the old length, and the ancestors.
    #[inline]
    pub(super) fn grow(&mut self, pos: usize) {
        let delta = self
            .chunks
            .len_at_pos(pos)
            .wrapping_sub(self.lengths.inner[self.lengths.offset + pos]);
        Lengths::path_to_root(self.lengths.offset + pos)
            .for_each(|c| self.lengths.inner[c] = self.lengths.inner[c].wrapping_add(delta));
    }
    fn split(&mut self, py: Python<'_>, pos: usize) {
        let load = *self.load;
        let last_max = self.chunks.split(py, pos, load);
        self.maxes.insert(pos + 1, last_max);
        self.refresh_max(py, pos);
    }
    #[inline(always)]
    fn must_split_at(&self, pos: usize) -> bool {
        self.chunks.len_at_pos(pos) > self.load.max_size()
    }
    #[inline(always)]
    fn must_merge_at(&self, pos: usize) -> bool {
        self.chunks.len_at_pos(pos) <= self.load.min_size()
    }
}
