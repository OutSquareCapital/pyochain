# sorted_rs

This crate aims to centralize as much as possible the logic related to sorted containers.

The main crate then handle the bridge between the "pure rust" logic and the Python interface.

## Current perf improvements ideas

Non-exhaustive list of ideas to improve the performance of the current implementation. None is measured yet. Ordered by expected impact.

### Lookups: `add`, `contains`, `remove`, `discard`, `index`, `count`, `irange`

- Every comparison of `bisect` calls `__lt__` through Python, about 20 times per operation (one bisect over `maxes`, one over the chunk). The sort already has fast paths for ints, floats and latin strings (`KeysCheck`), the bisect has none.
  - Idea: store the type of the keys in `List`. It is set by the first insertion, and dropped for good as soon as one item doesn't match. `bisect` then matches on it, like `SortBy::sort`.
  - It has to be kept up to date by `append_item`, the three `ExtendKind` and `insert_in_chunk`.
- `List::count` restarts its right bisect from the start of `maxes`, instead of from the left result.

### `SortedKeyList`: key function called again on known keys

`keys` already holds the key of every item, but the key function is called again for:

- `extend` (`Big`) and `concat`: `n + m` calls instead of `m`.
- `extend` from another `SortedKeyList`: its keys are not reused.
- `reset`, which rebuilds the list from the values.

No benchmark uses a real key function yet.

### Slicing

- `sl[a:b]` builds a `Vec` of clones, then a `PyList` that increments each reference a second time. The views and `del_from_set` do the same. A lazy iterator with an exact length would avoid the intermediate `Vec`.

### Rebuilding the list

- `reset` clones every item, clears the list and sorts again, although the items are already sorted. Since `load` is not mutable from Python, the construction API should be rethought together with it.
- `x.extend(x)` sorts the whole list twice its size.

### Minor

- `Big` clones the existing values, then `clear` releases them.
- `Small` expands for each item. The thresholds `MIN_ITEMS = 4` and `4 * m >= n` of `Strategy` are not proven to be the best ones.

## Informations about sorted set operations

Reimplementing the sorted set operations from `sortedcontainers` has proven to be a bit tricky, due to many confusing and poorly abstracted conditional paths in the original implementation, as well as the added fact that we had to:

1. Abstract and separate this crate from the pyclasses
2. Handle the `RwLock` locks across crates

Below is some doc resulting in my work trying to map clearly the original impl.

### Summary

If the op is mutating, returns `()` else `Self`.

| name                        | mutating | arg kind | Atomic op | Path  |
| --------------------------- | -------- | -------- | --------- | ----- |
| union                       | false    | Tuple    | -         | **1** |
| intersection                | false    | Tuple    | -         | **2** |
| difference                  | false    | Tuple    | -         | **2** |
| symmetric_difference        | false    | Any      | -         | **2** |
| intersection_update         | true     | Tuple    | -         | **3** |
| symmetric_difference_update | true     | Any      | -         | **3** |
| difference_update           | true     | Tuple    | `discard` | **4** |
| update                      | true     | Tuple    | `add`     | **4** |

The `Atomic op` and `Path` columns describe the original `sortedcontainers` implementation. The current implementation doesn't use them: see [Paths in the current impl](#paths-in-the-current-impl).

### Execution paths in original sortedcontainers

#### 1. union -> update

1. `out = set(self.iter().chain(*iterables))` (set is effectively created once in `self.update()`)
2. `self._from_set(out)` -> `self.__init__(out)` -> `self.update(Arg::Set(out))` -> `concat_path::update(Arg::Set(out))`

#### 2. setop -> update

Same as `union`, but replaces step **1** with the corresponding set method.

#### 3. concat -> update

1. `self.set.method_correspondante(in)` (`in` is `Arg::Any` if sym_diff, `Arg::Tuple` if intersection)
2. `self.list.clear()`
3. `self.list.update(self.set)`

#### 4. concat -> len check -> update OR loop

1. `out = set(chain(*iterables))`
2. `if out_is_big {concat_path(Args::Set(out))} else {out.iter().for_each(method)}`

### Paths in the current impl

Every set operation goes through one of the two entry points of `SetLocked` ([`set.rs`](src/set.rs)): `op` for the non-mutating ones, `op_mut` for the mutating ones. The four original paths are merged into these two.

The `len` check of the original paths **4** is dropped (at least until running focused benchmarks), as it is not clear that it is worth the added complexity, since a rust `Vec` and a Python `list` clearly have different performance characteristics. `Dict::update` still has a similar heuristic (`10 * pairs.len() > inner.len()`).

#### 1. apply transform (`op`)

1. `out = self.set.method(in)` (`SetOp::call`)
2. `Set::wrap(out)`: the values of `out` are collected, then sorted into a new list.

#### 2. concat -> update (`op_mut`)

1. `self.set.method_correspondante(in)` (`SetOp::call_mut`)
2. `self.list.clear()`
3. the values of `self.set` are extended into the now empty list, which always takes the "empty list" path (full sort, then chunking).

The set is mutated before the list is rebuilt: see [Known gaps](#known-gaps).

## Invariants

Note: Wrote by Claude clanker, not rechecked toroughly.

The sorted containers rely on the invariants below. Most are **not** encoded in the types: they are maintained by hand across `inner.rs`, `chunks.rs` and `sort/collectors.rs`.

Notation:

- `values` holds the elements
- `keys` holds the sort keys (for `List`, `keys` and `values` are the same storage)
- `maxes` holds the last key of each chunk
- `load` is the load factor

### Structural

#### 1. Lockstep

- Invariant: `maxes.len() == keys.len() == values.len()`.
- Used by: `Bisect::new`, `expand`, `Locate::into_loc`, `last_chunk_loc`, `islice_bounds`.
- Checked in `debug.rs`: yes.

#### 2. Non-empty chunks

- Encoded by `Chunk` ([`chunks.rs`](src/chunks.rs)).

#### 3. Max mirror

- Invariant: `maxes[i] == keys[i].last()` for every `i`.
- Maintained by hand in: `inner.rs` (`remove_in_chunk`, `drop_chunks`, `refresh_max`), `updates.rs` (`List::split`, `List::expand`), `push_in_chunk`, `push_chunk`, `Bisect::append` and `Batch::extend_into`.
- Checked in `debug.rs`: yes.

#### 4. Key/value lockstep (KeyList only)

- Invariant: `keys[i].len() == values[i].len()` for every `i`.
- Maintained by `ChunksByKey`, whose methods always apply the same operation to `keys` and `values`.
- Checked in `debug.rs`: yes.

#### 5. Length total

- Invariant: `List::len() == Σ values[i].len()`.
- Equal to the root of the `lengths` tree, so it is maintained by `List::grow` and `List::build_lengths`.
- Checked in `debug.rs`: through the checks of 7.

#### 6. Chunk size bounds

- Invariant: `len <= max_size` (`2 * load`) for every chunk, and `len >= min_size` (`load / 2`) for every chunk except the last.
- Enforced by: `List::expand`, called after every change to a chunk (insertions, `shrink`, `DelRange::apply_on`): it splits as many times as needed, or merges with a neighbor, splitting the merged chunk back if needed. `Batch` never needs it: `Chunks::drain_split` builds the chunks directly with the sizes the splits would give when a run would make its chunk too large, and otherwise the chunk stays within bounds, so only `List::grow` repairs `lengths`. `DelStepped` calls `List::reshape`, the same without repairing `lengths`. `Chunked` (used by `Big` and `Repeated`) builds chunks of exactly `load` items, except the last.
- `load` is validated by `Load` ([`load.rs`](src/load.rs)).
- Checked in `debug.rs`: yes.

#### 7. Length tree (`lengths`)

- Invariant: `offset == values.len().next_power_of_two() - 1` and `inner.len() == offset + values.len()` (so empty if and only if there is no chunk), each internal node equals the sum of its children, and the nodes without children are 0.
- Always built, unlike `sortedcontainers`: reads (`index_of`, `pos_at`) take `&self`, so they only need the read lock.
- Relied on by: `List::grow` (only when the chunk count doesn't change: the leaf still holds the old length), `loc_at`, `pos_at`.
- When the number of chunks changes, `List::build_lengths` (`Lengths::build`) repairs it from the first changed chunk: once per merge or group of splits in `List::expand`, per `drop_chunks`, once after all the runs in `Batch::apply_on`, and once after all the chunks of `DelStepped::apply_on` (which uses `List::reshape` and `List::remove_chunks`, the variants that don't repair it). It rebuilds the whole tree when the depth changes, and builds it from the first leaf for `Chunked` and the first chunk of `List::append`.
- Checked in `debug.rs`: yes.

### Locations

#### 8. `Loc` validity

- Invariant: `pos < maxes.len()` and `idx <= keys[pos].len()`.
- `idx == len` is only valid as an end sentinel (`last_chunk_loc` in `inner.rs`, `islice_bounds` in `iter/builder.rs`) or as an insertion position (`List::next_sorted`), never as an element access.
- `pos == maxes.len()` (with `idx == 0`) is only valid as the end sentinel of `Groups` in `repeat.rs` (`Loc::next` past the last item, `group_end` of the last group) and of `Chunks::advance` (`stop` of a contiguous `Slice::delete_from`), never as an element access.
- `Chunks::advance` never returns `idx == len`: a location at the end of a chunk is `(pos + 1, 0)`. `DelRange` relies on it: the chunk of `stop` always keeps an item, and its max never changes.

#### 9. Bisect results

- Invariant: `Bisect::AtLoc(loc)` returns `loc.idx <= chunk.len()`, so `Vec::insert` at that index is in bounds.

### Preconditions

#### 10. Bounds normalization

- Invariant: `Bounds { start, stop }` satisfies `start < stop <= len` before reaching `Placement::new`, `SliceIdxs::into_fwd`, `set_pos_usize`, or `Search::index`.
- Established by `try_normalize` for `index` and `islice`. For slices, by `From<PySliceIndices> for Bounds` together with the `start >= stop => NoOp` guard of `Slice::try_new`.
- `set_pos_usize` doesn't check its index (`debug_assert!` only). The callers that can receive an index from Python go through `try_set_pos_usize`: `Locate::into_loc` and `set_pos`.
- `del_all` additionally relies on deleting the indices in decreasing order, so the remaining ones stay below the shrinking length.
- `Bounds` has `pub` fields, so nothing prevents misuse.

#### 11. Non-empty list for index operations

- Invariant: `index` operations call `try_normalize` first.
- Relied on by: `Search::new`, called by `List::index` (`Bisect::Empty` is `unreachable!()` there).
- `Search::count` in `search.rs` (values as keys) has the same `unreachable!()` on the right bound, but doesn't go through `try_normalize`: it relies on the `Bisect::AtLoc` of the left bound, which implies a non-empty list.

#### 12. Monotonic order

- Invariant: `bisect_right(v) >= bisect_left(v)` and `min.pos <= max.pos` for every range.
- Without it, the arithmetic in `count` and `get_slice` underflows.

#### 13. Non-zero step

- Invariant: `Slice::try_new` never matches `Nb::Zero`. It is UB otherwise (`unreachable_unchecked`).
- Relies on `slice.indices` rejecting a zero step.

### Sorted batches

#### 14. Sorted input

- Invariant: the items of a `SortedVec` are in non-decreasing order of their key, and `List::next_sorted` is only called on a non-empty list.
- Established by: `SortedVec::from_iter` and `SortedVec::from_vec` (sort), and `IntoList::extend_into`, which only picks `Medium` and `Small` when the list isn't empty.
- Relied on by: `List::next_sorted` (compares from the previous location, never goes back), `LocIdxs::locate`, `Stream::extend_into`.

#### 15. Batch application

- Invariant: every location of a `Batch` is computed against the list before any insertion, then applied from the last chunk to the first, so a split never shifts a location that wasn't applied yet. A merge would: `Batch` only calls `List::grow`, which only repairs `lengths`, or `Chunks::drain_split`, which only replaces the chunk of the run.
- `Chunk::insert_many` (`unsafe`: `ptr::copy`, `ptr::write`, `set_len`) requires one location per item, with sorted indices, each `<= len`. Not covered by Rust unit tests: only exercised through `Batch` by the Python tests.

### Known gaps

- `pyclasses/collection.rs`: `read` / `write` raise a `RuntimeError` whenever the lock is already held for writing (for `read`) or held at all (for `write`), instead of waiting. This covers re-entrant calls from Python callbacks, but also contention between threads, which should wait instead.
- `IntoList::PyIter` is consumed lazily, inside `List::extend`. The Python code of the iterable, of the key function and of `__lt__` therefore runs while the write lock is held.
- Some updates aren't atomic:
  - `ExtendKind::Small::extend_into` (`Stream`) compares and inserts item by item, so an exception leaves a partial update;
  - `reset`, `Dict::update` and `SetLocked::op_mut` call `clear` and then re-sort, so an exception in the second step leaves the list empty (for `op_mut`, with the Python set already updated).
  - `Medium` locates every item before mutating anything, and `Big` sorts before `clear`: both are atomic.
- `iter/core.rs` marks `InnerRef` as `Send` and `Sync`, and releases the read lock before iterating. Mutating the list while an iterator is alive is a data race in Rust terms; only the GIL currently prevents it.
- The iterator cursor (`iter/cursor.rs`) packs `pos` in the 32 high bits of a `u64`. `idx` is bounded by `Load` (invariant 6), `pos` is not: the number of chunks depends on the total length. It overflows past `2^32` chunks, i.e. about 4 billion elements with `load = 1`, or about 2 trillion with the default load. Two fixes are possible, none applied yet:
  - a split of the bits that depends on `load`, at the cost of a variable shift on every `next`;
  - cursors specialized on a constant split, with one pyclass per split (generated with the existing macros). Same cost as today (constant shift), so no perf gain or loss. A strict guarantee for small loads needs about 61 bits for `pos`, so several splits.

## Statically known runtime checks

Note: Wrote by Claude clanker, not rechecked toroughly. Planned to be used as a TODO list.

Runtime checks whose outcome is already fixed by the type or by the call site. Each group below is a candidate for encoding, so the check can disappear. The sites are listed by file and function.

### Witness `NonEmpty` list

A list with at least one chunk (`maxes` and `values` non-empty). Encoding it removes the `unreachable!()` calls and the `len() - 1` on `maxes` and `values`.

| File              | Code                              | Note                                |
| ----------------- | --------------------------------- | ----------------------------------- |
| `list.rs`         | `Bisect::Empty => unreachable!()` | [^6]                                |
| `bisect.rs`       | `Self::Empty => unreachable!()`   | [^7]                                |
| `bisect.rs`       | `Self::MaxesLen(pos - 1)`         | [^8]                                |
| `inner.rs`        | `self.maxes.len() - 1`            | [^12]                               |
| `inner.rs`        | `self.maxes.len() - 1`            | [^25]                               |
| `ops.rs`          | `list.chunks.len() - 1`           | in `Locate::into_loc`, `Last`       |
| `ops.rs`          | `list.chunks.len() - 1`           | in `Locate::into_loc`, `InLastList` |
| `inner.rs`        | `self.chunks.values().len() - 1`  | in `set_pos`                        |
| `inner.rs`        | `self.chunks.values()[0].len()`   | in `set_pos_usize`                  |
| `ops.rs`          | `list.chunks.values()[0].len()`   | [^10]                               |
| `ops.rs`          | `list.chunks.values()[0].len()`   | [^11]                               |
| `iter/builder.rs` | `self.chunks.values().len() - 1`  | in `islice_bounds`                  |

[^6]: in `count`; reached only after `Bisect::AtLoc` on the left bound

[^7]: in `Search::new`; reached only after `try_normalize`

[^8]: in `Bisect::new`; guarded by the `is_empty` check above it

[^10]: in `Locate::new`; guarded by `length >= 2`

[^11]: in `Locate::new`; guarded by `length >= 2`

[^12]: in `last_chunk_loc`; called by `irange_bounds` (guarded by `is_empty`), `Bisect::get_bound` and `fwd_extract` (non-empty slice)

[^25]: in `List::next_sorted`; only reached from `Medium` and `Small`, which require a non-empty list

### Witness `Bounds` (`start < stop <= len`)

Built once by `try_normalize` (or, for slices, by `From<PySliceIndices> for Bounds`), then passed to the consumers. Encoding it removes the subtractions and ordering assumptions in them.

| File              | Code                                                | Note                              |
| ----------------- | --------------------------------------------------- | --------------------------------- |
| `slice.rs`        | `self.indices.stop - self.indices.start`            | in `SliceIdxs::into_fwd`          |
| `slice.rs`        | `debug_assert!(indices.stop <= ref_len)`            | in `Slice::try_new`               |
| `search.rs`       | `index < bounds.start`                              | [^13]                             |
| `slice.rs`        | `idxs.into_fwd()`                                   | in `extract_from`, `Backward`     |
| `slice.rs`        | `list.set_pos_usize(self.start)`                    | in `fwd_extract`                  |
| `slice.rs`        | `list.set_pos_usize(self.stop)`                     | in `fwd_extract`                  |
| `slice.rs`        | `Loc::with_idx(min.idx + (self.stop - self.start))` | in `fwd_extract`                  |
| `slice.rs`        | `list.set_pos_usize(idx)`                           | [^14]                             |
| `slice.rs`        | `idxs.stop - 1`                                     | in `extract_from`, `BackwardStep` |
| `iter/builder.rs` | `self.set_pos_usize(bounds.start)`                  | in `islice_bounds`                |
| `iter/builder.rs` | `self.set_pos_usize(bounds.stop)`                   | in `islice_bounds`                |
| `bounds.rs`       | `if i.step > 0 { .. } else { .. }`                  | [^27]                             |
| `bounds.rs`       | `Bounds::new(start, stop.cast_unsigned())`          | [^16]                             |

[^13]: in `Placement::new`; ordering comparisons

[^14]: in `del_all`; also relies on the decreasing order of the deleted indices

[^16]: in `try_normalize`; this is where the witness is created for `index` and `islice`

[^27]: in `From<PySliceIndices> for Bounds`; this is where the witness is created for slices, with the `start >= stop => NoOp` guard of `Slice::try_new` covering the empty case

### Witness `NonZeroIsize` (step)

| File       | Code                                                  | Note  |
| ---------- | ----------------------------------------------------- | ----- |
| `slice.rs` | `ops::Nb::Zero => unsafe { unreachable_unchecked() }` | [^21] |
| `slice.rs` | `let step = i.step.into();`                           | [^22] |

[^21]: in `Slice::try_new`; removing the variant removes the `unsafe`

[^22]: in `Slice::try_new`; the place where the witness is created

### Witness `Split` (`MustSplit` guard)

| File        | Code                                 | Note  |
| ----------- | ------------------------------------ | ----- |
| `chunks.rs` | `self.0[pos].split_off(load)`        | [^23] |
| `chunks.rs` | `self.values.0[pos].split_off(load)` | [^24] |

[^23]: in `Chunks::split`, called by `List::split`; guarded by `must_split_at` (`keys()[pos].len() > max_size()`) in `List::expand`

[^24]: in `ChunksByKey::split`; same guard, shared with `keys`

## Other classified sites

Sites that are not statically encodable as above. They are kept here so the inventory is complete.

### I: internal invariant

Depends on the structure (lockstep, Loc validity, sorted order), not on a type that could hold it.

- `inner.rs`: `expand` (`keys()[pos]`, inserts at `pos + 1`), `Delete::extend_into` (`len -= 1`), `refresh_max` (`keys()[pos]`), `last_chunk_loc` (`keys()[pos].len()`), `List::next_sorted` (`maxes[loc.pos + 1..last]`, `keys()[pos][low..]`).
- `inner.rs` (chunk updates): `shrink` (`keys()[pos]`, `count() == len` before removing), `remove_in_chunk` (`end() == len`), `drop_chunks` (`span` removed from chunks and `maxes`).
- `updates.rs`: `List::expand` (`pos.saturating_sub(1)` and `maxes.remove(pos + 1)` when merging, `pos += 1` after each split, `wrapping_add` of the two's complement difference on `lengths`), `List::split` (inserts at `pos + 1`).
- `search.rs`: `Search::count` with values as keys (`len() - index_of`, `right.idx - left.idx`, sorted order).
- `chunks.rs`: `Chunks::get_at`, `insert_in_chunk`, `remove_in_chunk`, `len_of_chunk`, `last_in_chunk`, `drain_from` and `drain_split` (`idxs[0]`, `len() - idxs.len()`); `Chunk::insert_many` (see invariant 15), `remove` and `split_off` (see invariant 2).
- `bisect.rs`: `Bisect::new` (`keys()[pos]`), `resolve` (`vec[mid]`).
- `ops.rs`: `Expand::new` (`keys()[pos]`), `Locate::into_loc` (`keys()[pos].len() - 1`, `len + i`).
- `bounds.rs`: `try_normalize` (`len().cast_signed()`).
- `search.rs`: `Search::matches` (`eq_at`, `checked_loc_after`).
- `list_update.rs`: `Strategy::from_vec` (`4 * length`).
- `sort/collectors.rs`: `Chunked::chunk_lens` (`list.len = length`), `Batch::extend_into` (`len += idxs.len()`, `chunk_by` groups are never empty, `keys()[last]`), `Stream::extend_into` (`keys()[loc.pos]`, `len += 1`).
- `lengths.rs`: `loc_at` (tree indices on the path to the root), `pos_at` (`pos - offset`), `build` (`offset + pos`, `values[pos..]`, `(first + 2).next_power_of_two() - 1` ends the level of `first`).
- `slice.rs`: `fwd_extract` (`start_list[min.idx..max.idx]`), `get_slice` (range bounds).
- `slice.rs` (range deletion): `Bounds::into_del_range` (`start.pos + 1`, `start.idx..start_len`, `0..stop.idx`), `DelRange::extend_into` (cuts before `drop_chunks`, `whole.start` after it, `left.pos + 1`), `Slice::delete_from` (`stop - start`, `len -= count`), `Chunks::advance` (`self.0[from.pos..]`, `rest - chunk.len()`).
- `slice.rs` (reading with a step): `get_stepped` (`idxs.count` items, each one `step` after the previous: never past the last item), `ChunksByVal::retreat` (`self[..from.pos]`, `len - rest`, `rest - len`).
- `chunks.rs` (range deletion): `Chunk::remove` with a range (see invariant 2), `join_next` (`remove(pos + 1)`).
- `iter/impls.rs`: `inner_next` (`+ 1`), `inner_next_back` (`at - 1`).
- `iter/cursor.rs`: `load`, `new_pos`, `From<Loc> for u64` (packing).

### R: runtime (user data, external calls, cache state)

- `inner.rs`: `expand` (`lengths` clear and `expand_at`), `set_pos` (`last_len + index`, `index += len`), `try_set_pos_usize` (`index < len`), `set_pos_usize` (`lengths.build`, `pos_at`).
- `inner.rs`: `reset` (`Load::try_from`, validated before `clear`).
- `bisect.rs`: `Bisect::new` (`is_empty`, `pos == len`).
- `search.rs`: `Search::new` (`MaxesLen`).
- `inner.rs`: `shrink` and `List::expand` (chunk length, `chunks.len() > 1`).
- `ops.rs`: `Locate::new` (`-last < i`).
- `bounds.rs`: `try_normalize` (user inputs).
- `search.rs`: `Search::index` (bisect and `Placement` results).
- `list_update.rs`: `IntoList::try_new` (`cast_exact`, `read` on the other list, `try_iter`), `IntoList::extend_into` (`list.is_empty()`, `try_collect_with_size_hint_capacity` consumes the Python iterator), `Strategy::sorted` (`sort_vec(...)?` and `SortedVec::from_iter(...)?`).
- `item.rs`: `KeyFunc::val_to_key` and `KeyFunc::val_to_item` (the key function can raise).
- `sort/sorted.rs`: `SortedVec::from_iter` (`item?` on every item), `SortedVec::from_vec`.
- `sort/strategy.rs`: `SortBy::sort` (the first comparison error stops the sort by panicking, and is caught back as a `PyErr`; the result of the sort is then discarded).
- `sort/collectors.rs`: `LocIdxs::locate` and `List::next_sorted` (`rich_compare_bool` and `bisect` call `__lt__`, which can raise).
- `set.rs`: `SetLocked::op_mut` (the Python set is mutated before the list is cleared and rebuilt).
- `bisect.rs`: `resolve` (`func(...)?`, `__lt__`).
- `lengths.rs`: `pos_at` (`index - len`, `inner.get(child)` ends the descent).
- `iter/impls.rs`: `inner_next` and `inner_next_back` (`Option` guards).
- `iter/core.rs`: `from_owner` (read lock).
- `pyclasses/collection.rs`: `read`, `write` (lock already held).

### U: unsafe, FFI, external contract

- `bounds.rs`: `From<PySliceIndices>` (`cast_unsigned` relies on the `slice.indices` contract).
- `iter/impls.rs`: `yield_ptr` (`Py_INCREF`).
- `iter/core.rs`: `Deref` (`&*self.list`), `unsafe impl Send` and `Sync`.
- `iter/traits.rs`: `unwrap_unchecked` and `cast_unchecked` (FFI contract).
- `item.rs`:
  - `Item::as_key` (`Python::assume_attached`: the GIL must be held);
  - `SortKey::key_cast`, `long`, `float`, `latin` (`cast_unchecked` and unchecked reads, only valid once `KeysCheck` proved the types of every key);
  - `unsafe_object` (calls `tp_richcompare` directly);
- `sort/strategy.rs`: `KeysCheck::check_key` (`cast_unchecked`), `Object::from` (`(*ty).tp_richcompare`).
- `chunks.rs`: `Chunk::insert_many` (`ptr::copy`, `ptr::write`, `set_len`), `Chunk::last` (`unwrap_unchecked`, relies on invariant 2).
