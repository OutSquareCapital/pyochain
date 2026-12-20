# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## 🚀 Performance improvements

- `collections::PyoCounter::__getitem__` does not raise and catch a `KeyError` internally anymore when the key is missing.

## 🐞 Bug fixes

- `collections::{SortedList, SortedKeyList}` comparison methods raised `TypeError` with a `collections::{SortedSet, SortedKeySet}`, which are registered as `abc::PyoSequence` since 0.30.0 but did not implement the sequence protocol at the C level.
- **typing**: `PyoIterator::product` overloads accepted `repeat` as a positional argument, which raises a `TypeError` at runtime. It is now keyword-only. Thanks to [@stroxler](https://github.com/stroxler) for their contribution in [#139](https://github.com/OutSquareCapital/pyochain/pull/139).
- **typing**: `collections::Deque` constructor accepted `max_length` as a positional argument, while `Deque(5)` creates a `Deque` containing `5` at runtime. It is now keyword-only. `data` is now positional-only, as it already was at runtime (also in [#139](https://github.com/OutSquareCapital/pyochain/pull/139)).
- **typing**: `SetMut` constructor accepted `data` as a keyword argument, which raises a `TypeError` at runtime. It is now positional-only (also in [#139](https://github.com/OutSquareCapital/pyochain/pull/139)).
- **typing**: The signatures of `PyoIterator::{map_windows, map_windows_star}` are now consistent with their overloads, which `ty` and `pyrefly` check. Thanks to [@stroxler](https://github.com/stroxler) for their contribution in [#140](https://github.com/OutSquareCapital/pyochain/pull/140).

## 📖 Documentation

- The [migration guide from `sortedcontainers`](https://outsquarecapital.github.io/pyochain/sortedcontainers-migration/) has a new section with benchmarks, and more details on the implementation.
- The README has been rewritten, and is now also the home page of the website.
- The API overview is now generated from the docstrings, and lists every public class, function and constant.
- The docstrings of the sorted collections have been reworked, with fixes and more examples.
- Docstrings now link to the types and methods they mention whenever possible.
