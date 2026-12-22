# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Breaking Changes

- sorted collections must now be imported from `pyochain.collections.sorted` instead of `pyochain.collections`.
- `Option` and everything related to it (`Some`, `NONE`, `Null`, `option`, `then_if_some`...) must now be imported from `pyochain.option` instead of `pyochain.core`.
- `Result` and everything related to it (`Ok`, `Err`, `ResultUnwrapError`...) must now be imported from `pyochain.result` instead of `pyochain.core`.
- `Dict`, `Range`, `Seq`, `Set`, `SetMut` and `Vec` must now be imported from `pyochain.builtins` instead of `pyochain` or `pyochain.core`.
- `Iter` and `Peekable` must now be imported from `pyochain.iterator` instead of `pyochain` or `pyochain.core`.
- `SliceView` must now be imported from `pyochain.collections` instead of `pyochain` or `pyochain.core`.

## New Features

- Added `iterator.empty()` to create an empty `PyoIterator`.
- Added the `pyochain.prelude` module, which contains the classes and functions previously exported by `pyochain`, and `iterator`.
- Added the `prelude` extra, which makes the content of `pyochain.prelude` available without imports.
