use tap::prelude::*;

use crate::{bounds::Loc, chunks::ChunksByVal};
/// Quoting Grant Jenks:
/// > "a tree of pair-wise sums of the lengths of the lists. The tree is maintained as a dense binary tree."
///
/// See more [here](https://grantjenks.com/docs/sortedcontainers/implementation.html)
///
/// Unlike the original, the tree is always built: reads never have to build it, and only take `&self`.\
/// It is only empty when the list has no sublist.
#[derive(Debug, Default, Clone)]
pub struct Lengths {
    pub(super) inner: Vec<usize>,
    pub(super) offset: usize,
}

impl Lengths {
    /// Length of the list: the root of the tree.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.inner.first().copied().unwrap_or_default()
    }
    /// Index of `loc` in the list.
    pub(super) fn index_of(&self, loc: Loc) -> usize {
        if loc.pos == 0 {
            loc.idx
        } else {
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
    /// Repairs the tree after the sublists from `pos` changed, or were added or removed:
    /// the leaves before `pos` and the nodes above only them are left untouched,
    /// unless the number of sublists changed the depth of the tree, which is then rebuilt from the first leaf.\
    /// The leaves are written from there, then the nodes above them, level by level:
    /// on each level, from the ancestor of the first leaf to the end of the level.
    pub(super) fn build(&mut self, values: &ChunksByVal, pos: usize) {
        let offset = values.len().next_power_of_two() - 1;
        let pos = if offset == self.offset { pos } else { 0 };
        self.offset = offset;
        let leaf = offset + pos;
        self.inner.resize(leaf, 0);
        self.inner
            .extend(values[pos..].iter().map(|chunk| chunk.len()));
        Self::path_to_root(leaf).skip(1).for_each(|first| {
            (first..(first + 2).next_power_of_two() - 1).for_each(|node| {
                self.inner[node] = self.inner.iter().skip(2 * node + 1).take(2).sum();
            });
        });
    }
    /// Indices from `child` up to the root of the tree, both included.
    #[inline]
    pub(super) fn path_to_root(child: usize) -> impl std::iter::FusedIterator<Item = usize> {
        std::iter::successors(Some(child), |&c| c.checked_sub(1).map(|c| c / 2))
    }
}
