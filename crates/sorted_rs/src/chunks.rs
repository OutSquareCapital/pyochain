use derive_more::{Constructor, Deref, DerefMut, From, IntoIterator};
use pyo3::prelude::*;
use std::iter::{FlatMap, Flatten, Zip};
use std_tools::collections::WithCapacity;

use crate::{
    bounds::{At, AtRange, Loc, LocIdx},
    item::{Item, ItemRef, KeyFunc},
    types::{Pair, VecPy},
};
pub trait Chunks: Default + IntoIterator<Item: Item> + Send + Sync {
    type Ref<'a>: ItemRef<'a, Owned = Self::Item>
    where
        Self: 'a;
    type Func: KeyFunc<Item = Self::Item>;
    type IntoChunk: WithCapacity<Self::Item>;
    fn iter(&self) -> impl DoubleEndedIterator<Item = Self::Ref<'_>> + Clone;
    /// Returns a reference to the "keys" of the collection.\
    /// For collections sorted by *values*, this is equivalent to `InnerData::values`.\
    /// For collections sorted by *key*, this is equivalent to `KeysListsData::1`.
    fn keys(&self) -> &ChunksByVal;
    fn clone_ref(&self, py: Python<'_>) -> Self;
    fn values(&self) -> &ChunksByVal;
    /// Moves the last `run.len()` items of the chunk into the sublist of the run,
    /// each item at the matching location of `run`.
    fn drain_from(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc]);
    /// Like [`drain_from`](Self::drain_from), for a run that would make its sublist too large:
    /// the items of the sublist and of the run are moved once, straight into new sublists of `load` items,
    /// the last one taking the rest (`load < len <= 2 * load`), which replace the sublist.\
    /// Returns how many sublists replace it.
    fn drain_split(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc], load: usize) -> usize;
    fn remove_in_chunk(&mut self, at: At<impl LocIdx>);
    /// Removes the items of `range` that are `step` items apart from `range.start`, and returns how many.\
    /// Unlike the other methods, it can leave the sublist empty: the caller must then remove it.
    ///
    /// Each run of kept items between two removed ones is moved once, with a single copy.
    fn remove_stepped_in_chunk(&mut self, range: &AtRange, step: usize) -> usize;
    fn remove_chunks(&mut self, span: impl LocIdx);
    /// Moves the items of the chunk after `pos` at the end of it, and removes that chunk.
    fn join_next(&mut self, pos: usize);
    fn split(&mut self, py: Python<'_>, pos: usize, load: usize) -> Py<PyAny>;
    /// The item at `loc`, cloned.
    fn item_at(&self, py: Python<'_>, loc: Loc) -> Self::Item;
    /// Inserts `item` into the list at `loc`.
    fn insert_in_chunk(&mut self, loc: Loc, item: Self::Item);
    fn clear(&mut self);
    fn push_chunk(&mut self, py: Python<'_>, chunk: Self::IntoChunk) -> Py<PyAny>;
    fn push_in_chunk(&mut self, pos: usize, item: Self::Item);
    fn push_new_chunk(&mut self, item: Self::Item);
    #[inline(always)]
    fn len(&self) -> usize {
        self.keys().0.len()
    }
    /// End of the list, inside the last chunk.\
    /// Upper bound of bounded iterators: a reversed one starts from it, and stops if the list shrank below it meanwhile.
    #[inline]
    fn last_chunk_loc(&self) -> Loc {
        let pos = self.len() - 1;
        Loc::new(pos, self.len_at_pos(pos))
    }
    #[inline]
    fn len_to_loc(&self) -> Loc {
        Loc::with_pos(self.len())
    }
    #[inline(always)]
    fn len_at_pos(&self, pos: usize) -> usize {
        self.keys()[pos].len()
    }
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.keys().0.is_empty()
    }
    #[inline(always)]
    fn first_chunk_len(&self) -> usize {
        self.keys()[0].len()
    }
    #[inline(always)]
    fn last_chunk_len(&self) -> usize {
        self.keys()[self.len() - 1].len()
    }
}
#[derive(Deref, DerefMut, From, Debug, Default)]
pub struct ChunksByVal(Vec<Chunk>);
impl IntoIterator for ChunksByVal {
    type Item = Py<PyAny>;
    type IntoIter = Flatten<std::vec::IntoIter<Chunk>>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter().flatten()
    }
}

#[derive(Default)]
pub struct ChunksByKey {
    keys: ChunksByVal,
    values: ChunksByVal,
}
type ChunkPairIter = Zip<std::vec::IntoIter<Py<PyAny>>, std::vec::IntoIter<Py<PyAny>>>;
impl IntoIterator for ChunksByKey {
    type Item = Pair<Py<PyAny>>;
    type IntoIter = FlatMap<
        Zip<std::vec::IntoIter<Chunk>, std::vec::IntoIter<Chunk>>,
        ChunkPairIter,
        fn(Pair<Chunk>) -> ChunkPairIter,
    >;
    fn into_iter(self) -> Self::IntoIter {
        self.keys
            .0
            .into_iter()
            .zip(self.values.0)
            .flat_map(|(keys, values)| keys.0.into_iter().zip(values.0))
    }
}
impl Chunks for ChunksByVal {
    type Ref<'a> = &'a Py<PyAny>;
    type Func = ();
    type IntoChunk = VecPy;
    #[inline(always)]
    fn iter(&self) -> impl DoubleEndedIterator<Item = Self::Ref<'_>> + Clone {
        self.0.iter().flatten()
    }
    #[inline(always)]
    fn values(&self) -> &ChunksByVal {
        self
    }
    #[inline(always)]
    fn keys(&self) -> &ChunksByVal {
        self
    }
    fn clear(&mut self) {
        self.0.clear();
    }
    fn clone_ref(&self, py: Python<'_>) -> Self {
        self.iter_chunks()
            .map(|chunk| chunk.0.iter().map(|x| x.clone_ref(py)).collect::<Chunk>())
            .collect::<Vec<_>>()
            .into()
    }
    fn remove_chunks(&mut self, span: impl LocIdx) {
        span.remove_in(&mut self.0);
    }
    fn remove_in_chunk(&mut self, at: At<impl LocIdx>) {
        let chunk = &mut self[at.pos].0;
        at.idx.remove_in(chunk);
        debug_assert!(!chunk.is_empty());
    }
    fn remove_stepped_in_chunk(&mut self, range: &AtRange, step: usize) -> usize {
        let chunk = &mut self[range.pos].0;
        let len = chunk.len();
        debug_assert!(range.end <= len && step > 0);
        let removed = range.iter().len().div_ceil(step);
        let base = chunk.as_mut_ptr();
        // SAFETY: the length is set to `range.idx.start` first, so if dropping an item panics,
        // the items from there are leaked instead of dropped twice.
        // The `k`-th removed item is at `del = range.idx.start + k * step < range.idx.end <= len`,
        // and is dropped once.
        // Before it is dropped, `dst = range.idx.start + k * (step - 1) <= del`, and every copy writes below
        // `dst + run <= range.idx.start + (k + 1) * (step - 1)`, which is below the next removed item:
        // removed items are never overwritten before being dropped. `ptr::copy` handles the overlap.
        // Every item of `[0, len - removed)` is then initialized exactly once.
        unsafe {
            chunk.set_len(range.start);
            (0..removed).fold(range.start, |dst, k| {
                let del = range.start + k * step;
                std::ptr::drop_in_place(base.add(del));
                let src = del + 1;
                let run = if k + 1 < removed { step - 1 } else { len - src };
                std::ptr::copy(base.add(src), base.add(dst), run);
                dst + run
            });
            chunk.set_len(len - removed);
        }
        removed
    }
    fn join_next(&mut self, pos: usize) {
        let mut next = self.0.remove(pos + 1).0;
        self[pos].0.append(&mut next);
    }
    fn insert_in_chunk(&mut self, loc: Loc, item: Self::Item) {
        self[loc.pos].0.insert(loc.idx, item);
    }
    fn item_at(&self, py: Python<'_>, loc: Loc) -> Self::Item {
        self.get_at(loc).clone_ref(py)
    }
    fn split(&mut self, py: Python<'_>, pos: usize, load: usize) -> Py<PyAny> {
        let half = self.0[pos].split_off(load);
        let max = half.last().clone_ref(py);
        self.0.insert(pos + 1, half);
        max
    }
    fn drain_from(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc]) {
        self.0[idxs[0].pos].insert_many(idxs, chunk.drain(chunk.len() - idxs.len()..));
    }
    fn drain_split(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc], load: usize) -> usize {
        let pos = idxs[0].pos;
        let total = self.len_at_pos(pos) + idxs.len();
        let full = (total - load - 1) / load;
        let mut old = std::mem::take(&mut self.0[pos].0).into_iter();
        let mut new = chunk
            .drain(chunk.len() - idxs.len()..)
            .zip(idxs)
            .map(|(item, loc)| (loc.idx, item))
            .peekable();
        let mut moved = 0;
        // An item of the run goes before the item of the sublist at its index, and after the previous items of the run.
        // The items of the sublist between two of them are moved as one block.
        let chunks = std::iter::repeat_n(load, full)
            .chain(std::iter::once(total - full * load))
            .map(|len| {
                let mut out = VecPy::with_capacity(len);
                while out.len() < len {
                    new.next_if(|(idx, _)| *idx == moved)
                        .map(|(_, item)| out.push(item))
                        .unwrap_or_else(|| {
                            let room = len - out.len();
                            let count = new.peek().map_or(room, |(idx, _)| (idx - moved).min(room));
                            out.extend(old.by_ref().take(count));
                            moved += count;
                        });
                }
                out
            })
            .map(Chunk::from)
            .collect::<Vec<_>>();
        self.0.splice(pos..=pos, chunks);
        full + 1
    }
    fn push_chunk(&mut self, py: Python<'_>, chunk: Self::IntoChunk) -> Py<PyAny> {
        let chunk = Chunk::from(chunk);
        let max = chunk.last().clone_ref(py);
        self.0.push(chunk);
        max
    }
    fn push_in_chunk(&mut self, pos: usize, item: Self::Item) {
        self.0[pos].0.push(item);
    }
    fn push_new_chunk(&mut self, item: Self::Item) {
        self.0.push(Chunk::new(item));
    }
}
impl Chunks for ChunksByKey {
    type Ref<'a> = Pair<&'a Py<PyAny>>;
    type Func = Py<PyAny>;
    type IntoChunk = ChunkKey;
    #[inline(always)]
    fn iter(&self) -> impl DoubleEndedIterator<Item = Self::Ref<'_>> + Clone {
        self.keys
            .0
            .iter()
            .zip(&self.values.0)
            .flat_map(|(keys, values)| keys.iter().zip(values.iter()))
    }
    #[inline(always)]
    fn keys(&self) -> &ChunksByVal {
        &self.keys
    }
    #[inline(always)]
    fn values(&self) -> &ChunksByVal {
        &self.values
    }
    fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }
    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            keys: self.keys.clone_ref(py),
            values: self.values.clone_ref(py),
        }
    }
    fn item_at(&self, py: Python<'_>, loc: Loc) -> Self::Item {
        (
            self.keys.get_at(loc).clone_ref(py),
            self.values.get_at(loc).clone_ref(py),
        )
    }
    fn split(&mut self, py: Python<'_>, pos: usize, load: usize) -> Py<PyAny> {
        let max = self.keys.split(py, pos, load);
        let half = self.values.0[pos].split_off(load);
        self.values.0.insert(pos + 1, half);
        max
    }
    fn remove_chunks(&mut self, span: impl LocIdx) {
        self.keys.remove_chunks(span);
        self.values.remove_chunks(span);
    }
    fn remove_stepped_in_chunk(&mut self, range: &AtRange, step: usize) -> usize {
        self.keys.remove_stepped_in_chunk(range, step);
        self.values.remove_stepped_in_chunk(range, step)
    }
    fn join_next(&mut self, pos: usize) {
        self.keys.join_next(pos);
        self.values.join_next(pos);
    }
    fn insert_in_chunk(&mut self, loc: Loc, (key, value): Self::Item) {
        self.keys.insert_in_chunk(loc, key);
        self.values.insert_in_chunk(loc, value);
    }
    fn remove_in_chunk(&mut self, at: At<impl LocIdx>) {
        self.keys.remove_in_chunk(at);
        self.values.remove_in_chunk(at);
    }
    fn drain_from(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc]) {
        self.keys.drain_from(&mut chunk.keys, idxs);
        self.values.drain_from(&mut chunk.values, idxs);
    }
    fn drain_split(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc], load: usize) -> usize {
        self.values.drain_split(&mut chunk.values, idxs, load);
        self.keys.drain_split(&mut chunk.keys, idxs, load)
    }
    fn push_chunk(&mut self, py: Python<'_>, chunk: Self::IntoChunk) -> Py<PyAny> {
        let max = self.keys.push_chunk(py, chunk.keys);
        self.values.0.push(chunk.values.into());
        max
    }
    fn push_in_chunk(&mut self, pos: usize, (key, value): Self::Item) {
        self.keys.push_in_chunk(pos, key);
        self.values.push_in_chunk(pos, value);
    }
    fn push_new_chunk(&mut self, (key, value): Self::Item) {
        self.keys.push_new_chunk(key);
        self.values.push_new_chunk(value);
    }
}
impl ChunksByVal {
    #[inline]
    pub(super) fn eq_at(&self, loc: Loc, x: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.get_at(loc).bind(x.py()).eq(x)
    }
    pub(super) fn iter_chunks(&self) -> impl DoubleEndedIterator<Item = &Chunk> + Clone {
        self.0.iter()
    }
    #[inline]
    pub(super) fn get_at(&self, loc: Loc) -> &Py<PyAny> {
        &self[loc.pos][loc.idx]
    }
    pub(super) fn iter_locs(&self, start: Loc) -> impl Iterator<Item = Loc> + '_ {
        std::iter::successors((!self.is_empty()).then_some(start), |&loc| {
            self.loc_after(loc)
        })
    }
    pub(super) fn loc_after(&self, loc: Loc) -> Option<Loc> {
        if loc.idx + 1 < self.len_at_pos(loc.pos) {
            Some(Loc::new(loc.pos, loc.idx + 1))
        } else {
            (loc.pos + 1 < self.len()).then(|| Loc::with_pos(loc.pos + 1))
        }
    }
}
#[derive(Constructor, From)]
pub struct ChunkKey {
    keys: VecPy,
    values: VecPy,
}
impl FromIterator<Pair<Py<PyAny>>> for ChunkKey {
    fn from_iter<I: IntoIterator<Item = Pair<Py<PyAny>>>>(iter: I) -> Self {
        iter.into_iter().collect::<Pair<Vec<_>>>().into()
    }
}
impl WithCapacity<Pair<Py<PyAny>>> for ChunkKey {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            keys: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }
    fn push(&mut self, (key, value): Pair<Py<PyAny>>) {
        self.keys.push(key);
        self.values.push(value);
    }
}
/// A sublist of a sorted list. Never empty.\
/// Only gives access to its items as a slice, so its length can only change through the methods below,
/// which never leave it empty.
#[derive(Debug, Deref, IntoIterator)]
#[deref(forward)]
#[into_iterator(ref)]
pub struct Chunk(VecPy);
impl FromIterator<Py<PyAny>> for Chunk {
    fn from_iter<I: IntoIterator<Item = Py<PyAny>>>(iter: I) -> Self {
        iter.into_iter().collect::<VecPy>().into()
    }
}
impl From<VecPy> for Chunk {
    fn from(vec: VecPy) -> Self {
        debug_assert!(!vec.is_empty());
        Self(vec)
    }
}
impl Chunk {
    pub fn new(first: Py<PyAny>) -> Self {
        Self(vec![first])
    }
    pub fn last(&self) -> &Py<PyAny> {
        // SAFETY: the sublist is never empty, so `last` always returns `Some`.
        unsafe { self.0.last().unwrap_unchecked() }
    }
    /// Inserts every item of `items` before the element that is at the `idx` of the matching location of `locs`
    /// in the original `Vec`.\
    /// Items sharing the same index keep their relative order.
    ///
    /// Equivalent to calling `insert` for each item in reverse order, but each element is moved at most once,
    /// in a single backward pass, instead of shifting the whole tail on every insertion.\
    /// Takes a [`Drain`] so the caller can reuse the buffer the items come from.
    ///
    /// # Panics
    ///
    /// Panics if `idxs` and `items` don't have the same length,
    /// or if `idxs` isn't sorted or one is greater than the length.
    fn insert_many(&mut self, idxs: &[Loc], items: std::vec::Drain<'_, Py<PyAny>>) {
        let old_len = self.len();
        // `Drain` is a std `ExactSizeIterator`: the unsafe code below can trust its length.
        let new_len = old_len + items.len();
        debug_assert_eq!(idxs.len(), items.len(), "one location is expected per item");
        debug_assert!(
            idxs.is_sorted_by_key(|loc| loc.idx)
                && idxs.last().is_none_or(|last| last.idx <= old_len),
            "indices must be sorted and at most the length"
        );
        self.0.reserve(items.len());
        let base = self.0.as_mut_ptr();
        let mut src_end = old_len;
        let mut dst_end = new_len;
        items.zip(idxs).rev().for_each(|(item, &Loc { idx, .. })| {
            let count = src_end - idx;
            dst_end -= count + 1;
            // SAFETY: the capacity holds `new_len` elements.
            // `[idx, src_end)` are initialized elements not moved yet, and since `dst_end >= src_end` is kept
            // by the sorted indices, the destination `[dst_end + 1, dst_end + 1 + count)` only overlaps
            // elements that were already moved or never initialized. `ptr::copy` handles the overlap.
            unsafe {
                std::ptr::copy(base.add(idx), base.add(dst_end + 1), count);
                std::ptr::write(base.add(dst_end), item);
            }
            src_end = idx;
        });
        // SAFETY: every slot of `[0, new_len)` is now initialized exactly once:
        // `[0, src_end)` never moved, and `dst_end == src_end` once all items are written.
        unsafe { self.0.set_len(new_len) };
    }
    /// Both halves must keep at least one item.
    fn split_off(&mut self, at: usize) -> Self {
        debug_assert!(0 < at && at < self.0.len());
        Self(self.0.split_off(at))
    }
}
impl Loc {
    #[must_use]
    const fn with_pos(pos: usize) -> Self {
        Self::new(pos, 0)
    }
}
