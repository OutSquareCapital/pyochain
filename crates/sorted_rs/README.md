# sorted_rs

This crate aims to centralize as much as possible the logic related to sorted containers.

The main crate then handle the bridge between the "pure rust" logic and the Python interface.

## Current perf improvements ideas

Non-exhaustive list of ideas to improve the performance of the current implementation. None is measured yet. Ordered by expected impact.

### Partially sorted inputs

Creating a sorted container from a partially sorted input (e.g a list of ranges) is slower than original implementation due to the differences in the sorting algorithm of `PyList::sort` and `Vec::sort`.

### Lookups: `add`, `contains`, `remove`, `discard`, `index`, `count`, `irange`

- Every comparison of `bisect` calls `__lt__` through Python, about 20 times per operation (one bisect over `maxes`, one over the chunk). The sort already has fast paths for ints, floats and latin strings (`KeysCheck`), the bisect has none.
  - Idea: store the type of the keys in `List`. It is set by the first insertion, and dropped for good as soon as one item doesn't match. `bisect` then matches on it, like `SortBy::sort`.
  - It has to be kept up to date by `append`, the three branches of `IntoList::extend_into` and `insert_in_chunk`.
  - The same knowledge would decide, for set operations, between filtering the existing list (`Set::retain`, `Set::filtered`) and sorting the result again (`Set::rebuild`): sorting again is almost free on ints, not on keys without a fast path.
- `List::count` restarts its right bisect from the start of `maxes`, instead of from the left result.

### `SortedKeyList`: key function called again on known keys

`keys` already holds the key of every item, but the key function is called again for:

- `extend` from another `SortedKeyList`: its keys are not reused.
- `reset`, which rebuilds the list from the values.

No benchmark uses a real key function yet.

### Slicing

- `sl[a:b]` builds a `Vec` of clones, then a `PyList` that increments each reference a second time. The views and `del_from_set` do the same. A lazy iterator with an exact length would avoid the intermediate `Vec`.

### Rebuilding the list

- `reset` clones every item, clears the list and sorts again, although the items are already sorted. Moving the chunks out (`IntoIterator` of `Chunks`) into `Chunked::extend_into` with the new `load` would need neither a sort nor a key call.
- The large batch of `IntoList::extend_into` sorts the `n` items of the list again together with the `m` new ones, although the `n` are already sorted. A linear merge of both straight into `Chunked` would need neither the `Vec` of `n + m` items nor the sort.
- `x.extend(x)` sorts the whole list twice its size.
- `__add__` (`IntoList::concat_into`) always sorts the whole list again, even for a small `x`. Copying the list then going through `IntoList::extend_into` would insert a small `x` as a batch.

### `DictLocked::__ror__`

- `DictLocked::__ror__` inserts the argument into an empty dict, then `self.data` with a second sort, its keys coming in insertion order. Copying `self` like `DictLocked::__or__`, then adding only the missing keys of the argument (`update_if_missing`, `set_default` instead of `update`, `insert`) would sort only the new keys.

### Set operations

- A non-set argument is converted to a `PySet` by `IntoSet::new`, even for operations that CPython runs without one (`union`, `difference`, `intersection`, `isdisjoint`, `intersection_update`).
- The threshold of `is_big` (`4 * len(other) > len(self)`, the one of sortedcontainers) is shared by every operation. For `difference`, the two paths don't cost the same as for the others: the small one removes each item of the argument from the list (`discard` + `List::remove`), the big one filters the whole list (`difference_update` + `Set::retain`). The crossover between them may sit elsewhere: argument sizes between `n / 10` and `n / 4` are to be benchmarked.
- No benchmark uses keys without a sort fast path (e.g. instances of a Python class), which is where filtering beats sorting again.

### Minor

- The batch insertion of `IntoList::extend_into` expands for each item. Its threshold `4 * m >= n` is not proven to be the best one.
- `IntoList::try_new` goes through the iterator protocol for a `list` or a `tuple` argument, instead of reading its items directly.
- `DelStepped::apply_on` refreshes the max of every touched chunk, even when its last item is kept.

## Known gaps

- Some updates aren't atomic: `reset`, `Set::rebuild` and the full re-sort of `IntoList::extend_into` call `clear` and then re-sort, so an exception in the second step leaves the list empty (for `rebuild`, with the Python set already updated).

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

[^25]: in `Batch::find_in`; only reached from `Small`, which requires a non-empty list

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
