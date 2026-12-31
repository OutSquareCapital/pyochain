# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Bug fixes

- **sorted**: `rev()` on `SortedDict`, `SortedKeyDict`, `SortedSet` and `SortedKeySet`, and `first()`, `last()` and `get()` on `SortedSet` and `SortedKeySet`, were declared in the stubs, but calling them raised an `AttributeError`.
- **typing**: `iterator.empty()` now returns `Iter[Never]` instead of `Iter[T]`. The previous typing caused false positives issues in some cases.
