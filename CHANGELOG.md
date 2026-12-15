# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## 🐞 Bug fixes

- `collections::{SortedList, SortedKeyList}` comparison methods raised `TypeError` with a `collections::{SortedSet, SortedKeySet}`, which are registered as `abc::PyoSequence` since 0.30.0 but did not implement the sequence protocol at the C level.
