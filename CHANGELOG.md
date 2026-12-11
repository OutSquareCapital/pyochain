# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## 🏆 Highlights

- Added free-threaded builds for Python 3.14 and 3.15 to PyPI wheels.
- All pyochain `abc` classes have now `abc.ABCMeta` as a metaclass, fixing `isinstance`/`issubclass` inconsistencies, and making them work with `ABCMeta.register` fully. No `__subclasshook__` is implemented however, due to the sheer amount of methods to check.

## Enhancements

- Changelogs are now accessible on the website documentation

## 🚀 Performance improvements

- Replaced internal `object` -> builtin conversions with C API calls instead of opaque VectorCalls on the type object pointer (see `pyo3_ext::TryFromPy` ). Should improve performance in hot loop were a lot of small `Vec` or `Seq`, for example, are created.
- `ABC::PyoMutableMapping` methods take `&Bound<'_, Self>` instead of `Bound<'_, Self>`, avoiding a `PyIncRef` on each call, improving performance in hot loops.

## 🐞 Bug fixes

- `{Dict, SortedDict}::pop` were converting the `key` to a `str` in case of error, and the `default` argument was not positionnal-only, inconsistent with typeshed stubs on `Mapping` protocols.
- `{Dict, SortedDict, abc::PyoMutableMapping}::pop` treated an explicit `None` _default_ as no default: `d.pop(missing_key, None)` raised `KeyError` instead of returning `None`.
- `PyoCounter::pop` returned `0` for a missing key (through `__missing__`) instead of raising `KeyError`, unlike `collections.Counter`.
- `SortedSet` comparisons were not handling `frozenset` objects.
- `SortedSet::__rsub__` was missing.
- `abc::PyoValuesView` wrongly herited from `abc::PyoSet`. This was not indicated in the stubs, so it _should not_ have been an issue anyway, unless on edge cases were code was checking functionality with `getattr` instead of subclassing.
