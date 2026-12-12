# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## 🏆 Highlights

### Set operations

Set methods and operators now follow the `collections::abc::Set` protocol rather than the `set`/`frozenset` builtins.

Since `pyochain` had to handle 3 different "kinds" of sets (abstract, builtin, sorted), each with their own types (mutable or not, by key...), this fixes inconsistencies between them, and resolve the implicit friction of `Set` and `SetMut` => "Should we follow the behavior of the builtins, or the abstract protocols?". Fast paths are preserved (e.g `Set.union(frozenset())` call the fast `PyNumber` C-API function instead of the generic `frozenset.union`), and besides the variadic arguments handling, flexibility is in fact improved.

| Methods                                                                                  | Impacted types                                            | Change                                                                                                                                                                    | Breaking |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| `union`, `intersection`, `difference`                                                    | `Set`, `SetMut`, `collections::{SortedSet, SortedKeySet}` | Take a single `Iterable` instead of variadic arguments. Chain the calls to combine several iterables, e.g `s.union(a).union(b)`.                                          | Yes      |
| `update`, `intersection_update`, `difference_update`                                     | `SetMut`, `collections::{SortedSet, SortedKeySet}`        | Take a single `Iterable` instead of variadic arguments. Chain the calls to combine several iterables, e.g `s.update(a)` then `s.update(b)`.                               | Yes      |
| `__and__`, `__or__`, `__sub__`, `__xor__`, `__rand__`, `__ror__`, `__rsub__`, `__rxor__` | `Set`, `SetMut`                                           | Accept any `Iterable` instead of only sets, like their corresponding methods already did, and like `collections::abc::Set` and `abc::PyoSet`, which they inherit from.    | No       |
| `__and__`, `__or__`, `__sub__`, `__xor__`, `__rand__`, `__ror__`, `__rsub__`, `__rxor__` | `Set`, `SetMut`                                           | **performance**: with a non-builtin set operand, directly call the underlying builtin set method instead of calling the operand's Python operator and copying the result. | No       |
| `__rsub__`                                                                               | `Set`, `SetMut`                                           | **bug fix**: computed `self - other` instead of `other - self`: `frozenset({1, 2}) - Set(1)` returned an empty `Set`.                                                     | No       |
| `__rsub__`                                                                               | `collections::SortedSet`                                  | **bug fix**: was missing.                                                                                                                                                 | No       |
| `__eq__`, `__ne__`, `__le__`, `__lt__`, `__ge__`, `__gt__`                               | `collections::SortedSet`                                  | **bug fix**: were not handling `frozenset` objects.                                                                                                                       | No       |
| `union`, `symmetric_difference` and their corresponding operators                        | `collections::SortedSet`                                  | **typing**: return the union of both element types (e.g `SortedSet[int].union(["a"])` is a `SortedSet[int \| str]`).                                                      | No       |
| set methods and their corresponding operators                                            | `abc::{PyoSet, PyoMutableSet}`                            | **typing**: accept any `Iterable`, as they already did at runtime.                                                                                                        | No       |
| most methods                                                                             | `Set`, `SetMut`                                           | **performance**: borrow their argument instead of taking ownership of it, avoiding a `PyIncRef` on each call.                                                             | No       |

## 💥 Breaking changes

- `collections::{SortedSet, SortedKeySet}::set` attribute is removed. Compare, test membership or apply set operations on the sorted set directly.

## ✨ Enhancements

- Added free-threaded builds for Python 3.14 and 3.15 to PyPI wheels.
- All pyochain `abc` classes have now `abc.ABCMeta` as a metaclass, fixing `isinstance`/`issubclass` inconsistencies, and making them work with `ABCMeta.register` fully. No `__subclasshook__` is implemented however, due to the sheer amount of methods to check.
- Changelogs are now accessible on the website documentation

## 🚀 Performance improvements

- Replaced internal `object` -> builtin conversions with C API calls instead of opaque VectorCalls on the type object pointer (see `pyo3_ext::TryFromPy` ). Should improve performance in hot loop were a lot of small `Vec` or `Seq`, for example, are created.
- `ABC::PyoMutableMapping` methods take `&Bound<'_, Self>` instead of `Bound<'_, Self>`, avoiding a `PyIncRef` on each call, improving performance in hot loops.

## 🐞 Bug fixes

- `{Dict, SortedDict}::pop` were converting the `key` to a `str` in case of error, and the `default` argument was not positionnal-only, inconsistent with typeshed stubs on `Mapping` protocols.
- `{Dict, SortedDict, abc::PyoMutableMapping}::pop` treated an explicit `None` _default_ as no default: `d.pop(missing_key, None)` raised `KeyError` instead of returning `None`.
- `PyoCounter::pop` returned `0` for a missing key (through `__missing__`) instead of raising `KeyError`, unlike `collections.Counter`.
- `abc::PyoValuesView` wrongly herited from `abc::PyoSet`. This was not indicated in the stubs, so it _should not_ have been an issue anyway, unless on edge cases were code was checking functionality with `getattr` instead of subclassing.
