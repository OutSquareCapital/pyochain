# Changelog

This changelog contains only the unreleased changes.

For prior releases, see them [in the docs](docs\changelogs)

## Highlights

### Prelude

The new `pyochain.prelude` module contains the most used names of `pyochain`: the built-in collections, `Option`, `Result`, everything related to them, `Iter`, `Peekable`, and the `iterator` module.

It can be used in two ways.

With an import, like any other module:

```python
from pyochain.prelude import Seq, Some, iterator

assert Seq(1, 2, 3).iter().next() == Some(1)
assert iterator.once(1).next() == Some(1)
```

Or without any import, like the Python builtins, by installing the `prelude` extra:

```bash
uv add "pyochain[prelude]" # or pip install "pyochain[prelude]"
```

```python
assert Seq(1, 2, 3).iter().next() == Some(1)
assert iterator.once(1).next() == Some(1)
```

The extra installs the `pyochain-prelude` package, which adds these names to the Python builtins when the interpreter starts, and declares them to type checkers with a `__builtins__.pyi` file.

It affects the whole environment: use it for applications, scripts and notebooks, not for libraries.

If you use `ruff`, disable `F821` (`undefined-name`), which type checkers already cover:

```toml
[tool.ruff.lint]
extend-ignore = ["F821"]
```

## Breaking Changes

- The `pyochain.core` module is removed, and `pyochain` now only exports its modules. All the names they contained, except `SliceView`, can still be imported from a single place with `pyochain.prelude`, or from the modules listed below.
- sorted collections and their views must now be imported from `pyochain.collections.sorted` instead of `pyochain.collections`.
- `Option` and everything related to it (`Some`, `NONE`, `Null`, `option`, `then_if_some`...) must now be imported from `pyochain.option` instead of `pyochain` or `pyochain.core`.
- `Result` and everything related to it (`Ok`, `Err`, `ResultUnwrapError`...) must now be imported from `pyochain.result` instead of `pyochain` or `pyochain.core`.
- `Dict`, `Range`, `Seq`, `Set`, `SetMut` and `Vec` must now be imported from `pyochain.builtins` instead of `pyochain` or `pyochain.core`.
- `Iter` and `Peekable` must now be imported from `pyochain.iterator` instead of `pyochain` or `pyochain.core`.
- `SliceView` must now be imported from `pyochain.collections` instead of `pyochain` or `pyochain.core`.
- `Iter` can no longer be instantiated directly. Use `iterator.new()` instead of `Iter()`, `iterator.from_iter()` instead of `Iter.from_iter()` and `Iter.wrap()`, and `iterator.of()` instead of `Iter.of()`.
- `from_count`, `from_fn`, `once`, `once_with`, `repeat` and `successors` are now functions of `pyochain.iterator` instead of class methods of `PyoIterator`, e.g `iterator.once(1)` instead of `Iter.once(1)`.
- The set operation methods of `PyoSet` and all its subclasses (`union`, `intersection`, `difference`, `symmetric_difference`, `is_subset`, `is_subset_strict`, `is_superset`, `is_superset_strict`, `is_disjoint`, `isdisjoint`), as well as `update`, `difference_update`, `intersection_update` and `symmetric_difference_update` of `SetMut`, `SortedSet` and `SortedKeySet`, now only accept positional arguments, like the builtin `set`.
- **typing**: The type parameters of the `pyochain.constructors` classes have changed. They now take the type that the constructor accepts and the type that it returns, e.g `FromIter[int, Vec[int]]` instead of `FromIter[int]`, and `Wrapper[list[int], Vec[int]]` instead of `Wrapper[int]`.

## Enhancements

- **typing**: `Range` was typed as accepting `int` arguments only, instead of `SupportsIndex`.
- **typing**: `PyoCounter.__or__` was typed as accepting only a `PyoCounter` with the same element type. It now accepts any `PyoCounter[S]` and returns a `PyoCounter[T | S]`, like `__add__` and `__xor__`.
- **typing**: `__rand__` of `PyoSet`, `Set`, `SetMut`, `SortedSet` and `SortedKeySet` was typed as returning the element type of the set. It now returns the element type of the other operand, like `dict.keys()`.
- **typing**: `Dict.from_keys()` without `value` is now typed as returning a `Dict[K, None]`. Before, the type of the values was unknown.
- **typing**: `SortedKeySet` declared an invalid type argument for its base class. `ty` did not recognize it as a subtype of `PyoSet` and `PyoMutableSet`.
- **typing**: An empty `Dict[K, V]()` was typed as a `Dict[str, V]`, whatever the type of `K`. It is now typed as a `Dict[K, V]`.
- **typing**: `PyoIterator.is_sorted()` and the `key` of `PyoIterator.is_sorted_by()` now require a type that implements `__le__` or `__ge__` by default, and `__lt__` or `__gt__` with `strict=True`. Before, any one of these four methods was accepted in both cases, which could raise a `TypeError`.
- **typing**: `Dict.from_iter()` was typed as returning a `Dict` with unknown keys and values in `ty` and `pyright`. It now returns a `Dict[K, V]` matching the pairs it receives.
- **typing**: `Seq` and `Set` were invariant in `pyrefly`. A `Seq[bool]` is now accepted where a `Seq[int]` is expected, as in `ty` and `pyright`.
- **typing**: `NONE` was typed as a `Null[Any]`. It is now typed as a `Null[Never]`, and the strict rules of `ty` and `pyrefly` no longer report an error when it is returned as an `Option[T]`.
- **typing**: `Option.ok_or()` and `Option.ok_or_else()` were typed as returning a `Result` with an unknown error type for the `Ok` variant. They now return a `Result[T, E]`, where `E` is the type of the provided error.
- **typing**: The stubs are now checked by `ty`, `pyrefly` and `zuban` in the CI, in addition to `basedpyright`.
- `Range::{start, stop, step}` are now readable from Python, just like it's counterpart in stdlib.

## New Features

- Added the `pyochain.iterator` module, which contains `Iter`, `Peekable`, and all the functions that create a `PyoIterator`.
- Added `iterator.empty()` to create an empty `PyoIterator`.
- Added the `pyochain.prelude` module and the `prelude` extra, see [Prelude](#prelude).
- Added `PyoIterator.adapt()` to pass an `Iterator` to a function who returns an `Iterator`, and continue the chain with its result, e.g `iterator.of("a;b").adapt(csv.reader, delimiter=";").map(...)`.
- Added `Result.and_then_try()` to call a function that can raise, and return the given exceptions as an `Err`, e.g `Ok("1").and_then_try(int, ValueError)`.
- Added `Pipe.try_into()`, available on iterators, collections, `Option` and `Result`, to convert an object with a function that can raise, and return the given exceptions as an `Err`, e.g `iterator.of("1", "2").map(int).try_into(Vec[int].from_iter, ValueError)`.
- `Option`, `Result`, and all the collections except `SliceView` can now be pickled, and copied with `copy.copy()` and `copy.deepcopy()`. Before, only `PyoCounter` and `NONE` could be pickled.
- Added the `pyochain.decorators` module, which contains `From` to convert the first argument of a function, `Into` to convert its return value, and `Catch` to return a `Result` instead of raising the given exceptions.

## Performance Improvements

- Comparing most collections no longer increments the reference count of the other operand.

## Bug Fixes

- `iterator.from_count()` raised an `OverflowError` when `start` or `step` did not fit in 32 bits. The limit is now the size of a pointer (64 bits on most platforms).
- `PyoIterator.tee()` raised a `TypeError` on a `Peekable`, and on subclasses of `PyoIterator` whose constructor does not accept a single iterable. It now always returns `Iter` instances, including for subclasses.
- `PyoIterator.{try_find, try_fold, try_for_each, try_reduce}` raised a `TypeError` with any callable other than a function or a lambda, e.g a class, a method or a builtin function.
- `PyoIterator.{all, any, find}` raised a `PanicException` when the predicate or the iterator raised an exception. The original exception is now raised.
- `Seq.__hash__()` with an unhashable element, and `Seq.__eq__()` with elements that can't be compared, raised a `PanicException`. They now raise the original exception, like `tuple`.
- Comparing a `Seq` with `==` to a subclass of `tuple`, e.g a `NamedTuple`, or a `Dict` to a subclass of `dict`, e.g a `defaultdict`, always returned `False`.
- `__eq__()` of `Seq`, `Dict`, `SliceView`, `Option` and `Result` returned `False` instead of `NotImplemented` for the types they don't support, e.g `Dict(a=1) == SortedDict(a=1)` was `False`, but `SortedDict(a=1) == Dict(a=1)` was `True`.
- Comparing a `Dict` with `==` to a `PyoCounter` always returned `False`, even with the same elements.
- `Dict.__eq__()` returned `False` when comparing the values raised an exception. The original exception is now raised, like `dict`.
- `PyoCounter.__ne__()` always returned `True` with a `dict`, even when `PyoCounter.__eq__()` also returned `True`.
- `<`, `<=`, `>` and `>=` raised a `TypeError` between a `Seq` and a subclass of `tuple`, and between a `Vec` and a subclass of `list` or a `UserList`.
- `<`, `<=`, `>` and `>=` raised a `TypeError` when the left operand was a `Seq`, a `Vec` or a `Deque`, and the right operand a `SortedList` or a `SortedKeyList`.
- `<`, `<=`, `>` and `>=` between a `Deque` and an unsupported type raised a `TypeError` with an empty message.
- Comparing a `Set` or a `SetMut` with `==` to a `StableSet`, a `SortedSet`, a `SortedKeySet` or to `dict.keys()` always returned `False`, even with the same elements.
- Comparing a `SortedSet` or a `SortedKeySet` to each other, to a `StableSet`, to a subclass of `set` or `frozenset`, or to `dict.keys()` always returned `False` with `==`, and raised a `TypeError` with `<`, `<=`, `>` and `>=`.
- `StableSet` only supported `==` and `!=`. `is_subset()`, `is_subset_strict()`, `is_superset()`, `is_superset_strict()` and their corresponding operators raised a `TypeError`, even with a builtin `set`. They now work like the ones of `dict.keys()`.
- `StableSet.intersection()` raised a `TypeError` with a builtin `set` or any other iterable that is not a pyochain set. It now accepts any iterable, like `union()` and `difference()`.

## Documentation

- The API overview now lists the modules of `pyochain`, with a link to the page of each one.
- The examples in the docstrings no longer import the names available in `pyochain.prelude`.
- The examples of the README have been reworked, with a new section on `pyochain.decorators`.

## Tests

- The tests of `range` from the CPython test suite are now ported for `Range`. Thanks to [@v-krishna07](https://github.com/v-krishna07) for their contribution in [#141](https://github.com/OutSquareCapital/pyochain/pull/141).
