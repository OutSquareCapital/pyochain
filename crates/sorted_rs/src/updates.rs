use pyo3::prelude::*;

use crate::{chunks::Chunks, lengths::Lengths, list::List};
impl<C: Chunks> List<C> {
    #[inline]
    pub(super) fn expand(&mut self, py: Python<'_>, pos: usize) {
        if self.must_merge_at(pos) && self.chunks.len() > 1 {
            let pos = pos.saturating_sub(1);
            self.chunks.join_next(pos);
            self.maxes[pos] = self.maxes.remove(pos + 1);
            self.lengths.inner.clear();
            if self.must_split_at(pos) {
                self.split(py, pos);
            }
        } else {
            self.grow(py, pos);
        }
    }
    /// [`expand`](Self::expand) without merging: the chunks before `pos` are left untouched.
    #[inline]
    pub(super) fn grow(&mut self, py: Python<'_>, mut pos: usize) {
        if self.must_split_at(pos) {
            while self.must_split_at(pos) {
                self.split(py, pos);
                pos += 1;
            }
        } else if self.lengths.is_built() {
            let delta = self
                .chunks
                .len_at_pos(pos)
                .wrapping_sub(self.lengths.inner[self.lengths.offset + pos]);
            Lengths::path_to_root(self.lengths.offset + pos)
                .for_each(|c| self.lengths.inner[c] = self.lengths.inner[c].wrapping_add(delta));
        }
    }
    fn split(&mut self, py: Python<'_>, pos: usize) {
        let load = *self.load;
        let last_max = self.chunks.split(py, pos, load);
        self.maxes.insert(pos + 1, last_max);
        self.refresh_max(py, pos);
        self.lengths.inner.clear();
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
