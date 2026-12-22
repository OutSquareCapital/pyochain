# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Breaking Changes

- sorted collections and their views must now be imported from `pyochain.collections.sorted` instead of `pyochain.collections`.
- `Option` and everything related to it (`Some`, `NONE`, `Null`, `option`, `then_if_some`...) must now be imported from `pyochain.option` instead of `pyochain` or `pyochain.core`.
- `Result` and everything related to it (`Ok`, `Err`, `ResultUnwrapError`...) must now be imported from `pyochain.result` instead of `pyochain` or `pyochain.core`.
- `Dict`, `Range`, `Seq`, `Set`, `SetMut` and `Vec` must now be imported from `pyochain.builtins` instead of `pyochain` or `pyochain.core`.
- `Iter` and `Peekable` must now be imported from `pyochain.iterator` instead of `pyochain` or `pyochain.core`.
- `SliceView` must now be imported from `pyochain.collections` instead of `pyochain` or `pyochain.core`.
- `Iter` can no longer be instantiated directly. Use `iterator.new()` instead of `Iter()`, `iterator.from_iter()` instead of `Iter.from_iter()` and `Iter.wrap()`, and `iterator.of()` instead of `Iter.of()`.
- `from_count`, `from_fn`, `once`, `once_with`, `repeat` and `successors` are now functions of `pyochain.iterator` instead of class methods of `PyoIterator`, e.g `iterator.once(1)` instead of `Iter.once(1)`.

## New Features

- Added `iterator.empty()` to create an empty `PyoIterator`.
- Added the `pyochain.prelude` module, which contains the classes and functions previously exported by `pyochain`, and `iterator`.
- Added the `prelude` extra, which makes the content of `pyochain.prelude` available without imports.

## Bug Fixes

- `iterator.from_count()` raised an `OverflowError` when `start` or `step` did not fit in 32 bits. The limit is now the size of a pointer (64 bits on most platforms).
- `PyoIterator.tee()` raised a `TypeError` on a `Peekable`, and on subclasses of `PyoIterator` whose constructor does not accept a single iterable. It now always returns `Iter` instances, including for subclasses.

## Documentation

- The API overview now lists the modules of `pyochain`, with a link to the page of each one.
