# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Bug fixes

- **typing**: `iterator.empty()` now returns `Iter[Never]` instead of `Iter[T]`. The previous typing caused false positives issues in some cases.
