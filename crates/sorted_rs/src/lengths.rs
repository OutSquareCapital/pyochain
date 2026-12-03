use tap::prelude::*;

use crate::{bounds::Loc, chunks::VecOfChunks};
/// Quoting Grant Jenks:
/// > "a tree of pair-wise sums of the lengths of the lists. The tree is maintained as a dense binary tree."
///
/// See more [here](https://grantjenks.com/docs/sortedcontainers/implementation.html)
#[derive(Debug, Default, Clone)]
pub struct Lengths {
    pub(super) inner: Vec<usize>,
    pub(super) offset: usize,
}

impl Lengths {
    pub const fn is_built(&self) -> bool {
        !self.inner.is_empty()
    }
    pub const fn is_not_built(&self) -> bool {
        self.inner.is_empty()
    }
    pub(super) fn may_build(&mut self, values: &VecOfChunks) {
        if self.is_not_built() {
            self.build(values);
        }
    }
    /// Index of `loc` in the list. Builds the tree first if `loc` is past the first chunk.
    pub(super) fn index_of(&mut self, values: &VecOfChunks, loc: Loc) -> usize {
        if loc.pos == 0 {
            loc.idx
        } else {
            self.may_build(values);
            self.loc_at(&loc)
        }
    }
    pub(super) fn loc_at(&self, loc: &Loc) -> usize {
        Self::path_to_root(self.offset + loc.pos)
            .take_while(|&c| c != 0)
            .filter(|c| c.is_multiple_of(2))
            .map(|c| self.inner[c - 1])
            .sum::<usize>()
            + loc.idx
    }
    pub fn pos_at(&self, index: usize) -> Loc {
        std::iter::successors(Some((0, index)), |&(pos, index)| {
            let child = pos * 2 + 1;
            self.inner.get(child).map(|&len| {
                if index < len {
                    (child, index)
                } else {
                    (child + 1, index - len)
                }
            })
        })
        .last()
        .unwrap()
        .pipe(|(pos, index)| Loc::new(pos - self.offset, index))
    }
    pub fn build(&mut self, values: &VecOfChunks) {
        debug_assert!(self.is_not_built());
        let levels = values.len().next_power_of_two().ilog2();
        self.offset = 2_usize.pow(levels) - 1;
        self.inner.resize(self.offset, 0);
        self.inner.extend(values.iter_chunks().map(|x| x.len()));
        (0..levels)
            .rev()
            .map(|level| 2_usize.pow(level))
            .for_each(|size| {
                let (parents, children) = self.inner[size - 1..].split_at_mut(size);
                parents
                    .iter_mut()
                    .zip(children.chunks(2))
                    .for_each(|(parent, pair)| *parent = pair.iter().sum());
            });
    }
    /// Indices from `child` up to the root of the tree, both included.
    #[inline]
    pub(super) fn path_to_root(child: usize) -> impl std::iter::FusedIterator<Item = usize> {
        std::iter::successors(Some(child), |&c| c.checked_sub(1).map(|c| c / 2))
    }
}
