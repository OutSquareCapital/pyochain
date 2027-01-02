# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Breaking changes

- **option**: The parameters of all the `Option` methods are now positional-only, e.g. `Some(1).zip(other=Some(2))` must be written `Some(1).zip(Some(2))`.
- **result**: The parameters of all the `Result` methods are now positional-only, e.g. `Ok(1).unwrap_or(default=2)` must be written `Ok(1).unwrap_or(2)`.

## Performance improvements

- **option/result**: Methods that leave the `Option` or `Result` unchanged, e.g. `map()` on an `Err` or `or_()` on a `Some`, now return the same object instead of creating a new one.

## Bug fixes

- **result**: `or_else()` and `unwrap_or_else()` now pass additional positional and keyword arguments to the given function, as declared in the stubs. This previously raised a `TypeError`.
- **sorted**: `rev()` on `SortedDict`, `SortedKeyDict`, `SortedSet` and `SortedKeySet`, and `first()`, `last()` and `get()` on `SortedSet` and `SortedKeySet`, were declared in the stubs, but calling them raised an `AttributeError`.
- **typing**: `iterator.empty()` now returns `Iter[Never]` instead of `Iter[T]`. The previous typing caused false positives issues in some cases.
