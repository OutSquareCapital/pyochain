use derive_more::{Constructor, Deref, DerefMut, From, IntoIterator};
use derive_new::new;
use pyo3::{prelude::*, types::PyString};
use pyo3_ext::args::BoundedEnum;
use std::borrow::Borrow;
use std_tools::collections::WithCapacity;
use tap::{Conv, Pipe};

use crate::{
    bounds::{At, AtRange, Loc, LocIdx, RawIrangeSpecs},
    item::{Item, ItemRef},
    iter::IrangeBounds,
    sort::{Identity, KeyFn, WithKey},
    types::{Pair, VecPy},
};
pub trait Chunks: Sized {
    type Item: Item;
    type Key<'py>: KeyFn<'py, Item = Self::Item>;
    type IntoChunk: WithCapacity<Self::Item>;
    /// The key of a value: borrowed when the values are their own keys.
    type KeyOf<'a, 'py: 'a>: Borrow<Bound<'py, PyAny>>;
    /// A stored item, borrowed.
    type Ref<'a>: ItemRef<Owned = Self::Item>
    where
        Self: 'a;
    /// Whether the keys are the values themselves: items with equal keys are then equal.
    const KEYS_ARE_VALUES: bool;
    fn key_of<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::KeyOf<'a, 'py>>;
    #[must_use]
    fn new_empty(&self, py: Python<'_>) -> Self;
    fn key_func<'py>(&self, py: Python<'py>) -> Self::Key<'py>;
    /// The item stored for `value`: itself, or its key and itself.
    fn item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item>;
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>>;
    /// The repr of the key function, if any.
    fn key_repr<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>>;
    /// Returns a reference to the "keys" of the collection.\
    /// For collections sorted by *values*, this is equivalent to `InnerData::values`.\
    /// For collections sorted by *key*, this is equivalent to `KeysListsData::1`.
    fn keys(&self) -> &VecOfChunks;
    fn clone_ref(&self, py: Python<'_>) -> Self;
    fn values(&self) -> &VecOfChunks;
    /// Moves the last `run.len()` items of the chunk into the sublist of the run,
    /// each item at the matching location of `run`.
    fn drain_from(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc]);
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
    fn loc_item(&self, loc: Loc) -> Self::Ref<'_>;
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
#[derive(new)]
pub struct ChunksWithKeys {
    #[new(default)]
    keys: VecOfChunks,
    #[new(default)]
    values: VecOfChunks,
    pub func: Py<PyAny>,
}
#[derive(Deref, DerefMut, From, Debug, Default, IntoIterator)]
pub struct VecOfChunks(Vec<Chunk>);
impl Chunks for ChunksWithKeys {
    type Item = Pair<Py<PyAny>>;
    type IntoChunk = ChunkKey;
    type Key<'py> = WithKey<'py>;
    type KeyOf<'a, 'py: 'a> = Bound<'py, PyAny>;
    type Ref<'a> = (&'a Py<PyAny>, &'a Py<PyAny>);
    const KEYS_ARE_VALUES: bool = false;
    fn key_of<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::KeyOf<'a, 'py>> {
        self.func.bind(value.py()).call1((value,))
    }
    fn new_empty(&self, py: Python<'_>) -> Self {
        Self::new(self.func.clone_ref(py))
    }
    fn key_func<'py>(&self, py: Python<'py>) -> Self::Key<'py> {
        self.func.clone_ref(py).into_bound(py).pipe(WithKey)
    }
    #[inline(always)]
    fn item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item> {
        Ok((self.key_of(&value)?.unbind(), value.unbind()))
    }
    #[inline(always)]
    fn keys(&self) -> &VecOfChunks {
        &self.keys
    }
    #[inline(always)]
    fn values(&self) -> &VecOfChunks {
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
            func: self.func.clone_ref(py),
        }
    }
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        let py = specs.0.py();
        IrangeBounds::with_keys(specs, self.func.bind(py))
    }
    fn key_repr<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
        self.func.bind(py).repr().map(Some)
    }
    fn loc_item(&self, loc: Loc) -> Self::Ref<'_> {
        (self.keys.get_at(loc), self.values.get_at(loc))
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
impl Chunks for VecOfChunks {
    type Item = Py<PyAny>;
    type IntoChunk = VecPy;
    type Key<'py> = Identity<'py>;
    type KeyOf<'a, 'py: 'a> = &'a Bound<'py, PyAny>;
    type Ref<'a> = &'a Py<PyAny>;
    const KEYS_ARE_VALUES: bool = true;
    fn irange<'py>(&self, specs: RawIrangeSpecs<'py>) -> PyResult<IrangeBounds<'py>> {
        specs.conv::<IrangeBounds>().pipe(Ok)
    }
    fn key_repr<'py>(&self, _py: Python<'py>) -> PyResult<Option<Bound<'py, PyString>>> {
        Ok(None)
    }
    fn key_of<'a, 'py>(&self, value: &'a Bound<'py, PyAny>) -> PyResult<Self::KeyOf<'a, 'py>> {
        Ok(value)
    }
    fn new_empty(&self, _py: Python<'_>) -> Self {
        Self::default()
    }
    fn key_func<'py>(&self, py: Python<'py>) -> Self::Key<'py> {
        Identity(py)
    }
    #[inline(always)]
    fn item(&self, value: Bound<'_, PyAny>) -> PyResult<Self::Item> {
        Ok(value.unbind())
    }
    #[inline(always)]
    fn values(&self) -> &VecOfChunks {
        self
    }
    #[inline(always)]
    fn keys(&self) -> &VecOfChunks {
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
    fn loc_item(&self, loc: Loc) -> Self::Ref<'_> {
        self.get_at(loc)
    }
    fn split(&mut self, py: Python<'_>, pos: usize, load: usize) -> Py<PyAny> {
        let half = self.0[pos].split_off(load);
        let max = half.last().clone_ref(py);
        self.0.insert(pos + 1, half);
        max
    }
    fn drain_from(&mut self, chunk: &mut Self::IntoChunk, idxs: &[Loc]) {
        let start = chunk.len() - idxs.len();
        self.0[idxs[0].pos].insert_many(idxs, chunk.drain(start..));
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
impl VecOfChunks {
    #[inline]
    pub(super) fn eq_at(&self, loc: Loc, x: &Bound<'_, PyAny>) -> PyResult<bool> {
        self.get_at(loc).bind(x.py()).eq(x)
    }
    #[inline(always)]
    pub(super) fn iter_owned(&self, py: Python<'_>) -> impl DoubleEndedIterator<Item = Py<PyAny>> {
        self.iter().map(move |x| x.clone_ref(py))
    }
    #[inline(always)]
    pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = &Py<PyAny>> + Clone {
        self.0.iter().flatten()
    }
    pub(super) fn iter_chunks(&self) -> impl DoubleEndedIterator<Item = &Chunk> + Clone {
        self.0.iter()
    }
    #[inline]
    pub(super) fn get_at(&self, loc: Loc) -> &Py<PyAny> {
        &self[loc.pos][loc.idx]
    }
    pub(super) fn loc_after(&self, loc: Loc) -> Loc {
        if loc.idx + 1 < self.len_at_pos(loc.pos) {
            Loc::new(loc.pos, loc.idx + 1)
        } else {
            Loc::with_pos(loc.pos + 1)
        }
    }
    pub(super) fn checked_loc_after(&self, loc: Loc) -> Option<Loc> {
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
    pub fn iter(&self) -> std::slice::Iter<'_, Py<PyAny>> {
        self.0.iter()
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
