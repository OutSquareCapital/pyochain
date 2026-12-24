# Migrating from sortedcontainers to pyochain

This document provides guidance on how to migrate from the `sortedcontainers` library to `pyochain`.

The main takeaways are:

- Use composition instead of heritance or monkey-patching
- Expect more conformance to python `collections::abc` protocols
- Massive performance improvements: **5x to 18x** faster indexing, and up to **336x** faster deletion of small slices (see [Performance](#performance))
- Full interop with the rest of pyochain library
- Full type-checking support
- Python 3.13 >= support. HOWEVER, older versions are not supported.

## General

- Classes are frozen, meaning that dynamically changing the class at runtime with things such as `__setattr__`, `__delattr__`, and `__dict__` will raise runtime errors.
- Heritance is **NOT** supported, all classes are marked as `typing::final`, and will raise runtime errors if you try to inherit from them. There are also no heritance relationships between the "concrete" sorted classes (`SortedKeyList` is not a subclass of `SortedList`), nor with python built-in types (`SortedDict` is not a subclass of `dict`, and `SortedSet` is not a subclass of `set`).
- Base classes/protocols who are type-checking only construct, such a `BaseSortedCollection`, are provided for duck-typing, if needed, and also allow to avoid duplicating the documentation.
- Implementation details living in rust are not accessible from Python: private methods and attributes (those starting with `_`), `DEFAULT_LOAD_FACTOR`, the `key` attribute of `SortedKeyList`, `SortedKeySet` and `SortedKeyDict`, and the underlying `set` of `SortedSet` and `SortedKeySet` (compare, test membership or apply set operations on the sorted set directly).
- `load` is not accessible either. You can however change the load factor by calling `reset` with a new value. If the provided `int` is less than 1, a value error will be raised at runtime. Note that passing a load of `0` will also crash the original `sortedcontainers`, but with more obscure errors due to downstream incorrect internal state.
- All classes are explicit: There's no implicit dynamic dispatch from a `SortedList` to a `SortedKeyList` if a `key` is provided. `SortedKeySet` and `SortedKeyDict` are also not "hidden".
- Method aliases, such as `bisect` for `bisect_left`, are not provided.
- Mutability and iteration edge cases are a bit different. Expect `pyochain::SortedList` to be closer to python `list` than `sortedcontainers::SortedList` in some cases. Tests at `tests/test_sorted` demonstrate the differences.
- `SortedKeyList` and `SortedKeySet` constructor arguments order is flipped: They take the `key` argument first, and the `iterable` second. The `key` must be provided explicitly as a _positional-only_ argument, instead of defaulting to an identity function (`SortedKeyList`) or to `None` (`SortedKeySet`).
- `index` arguments are positional-only, like `list.index`, instead of accepting keywords.
- Slicing (`__getitem__` with a `slice`) returns a `Vec` instead of a `list`, including on the `keys`/`values`/`items` views.
- Instances can not be pickled (hence not deep-copied with `copy.deepcopy`), nor weakly referenced.
- `irange`, `irange_key`, and `islice` _reverse_ argument does not exist anymore. Instead, call the `rev` method on the returned `DoubleEndedIterator` to reverse the iteration order. Calling it again will restore the original order.

## By classes

The following subsections provide a comparison of the `sortedcontainers`, `pyochain`, `builtins` and `ABCs` protocols APIs for each of the main sorted collection classes.

### SortedList/SortedKeyList

| Method                  | ABC                  | builtin              | sortedcontainers                                | pyochain                                      |
| ----------------------- | -------------------- | -------------------- | ----------------------------------------------- | --------------------------------------------- |
| `add`                   | —                    | —                    | inserts in sorted order                         | `AttributeError` → `append`                   |
| `append`                | appends at the end   | appends at the end   | `NotImplementedError` → `add`                   | inserts in sorted order                       |
| `insert`                | inserts at `index`   | inserts at `index`   | `NotImplementedError` → `add`                   | ignores `index`, forwards `value` to `append` |
| `update`                | —                    | —                    | inserts in sorted order                         | `AttributeError` → `extend`                   |
| `extend`                | appends at the end   | appends at the end   | `NotImplementedError` → `update`                | inserts in sorted order                       |
| `__setitem__`           | replaces element `i` | replaces element `i` | `NotImplementedError` → `__delitem__` and `add` | removes `i`, then inserts `v` in sorted order |
| `__setitem__` (slicing) | replaces the slice   | replaces the slice   | `NotImplementedError` → `__delitem__` and `add` | `TypeError`                                   |
| `reverse`               | reverses in place    | reverses in place    | `NotImplementedError` → `__reversed__`          | `NotImplementedError` → `rev`/`__reversed__`  |

### SortedSet/SortedKeySet

| Method                                                                                 | ABC         | builtin              | sortedcontainers     | pyochain                         |
| -------------------------------------------------------------------------------------- | ----------- | -------------------- | -------------------- | -------------------------------- |
| `issubset`                                                                             | —           | `issubset`           | `issubset`           | `AttributeError` → `is_subset`   |
| `issuperset`                                                                           | —           | `issuperset`         | `issuperset`         | `AttributeError` → `is_superset` |
| `union`/`intersection`/`difference`/`update`/`intersection_update`/`difference_update` | —           | variadic `Iterable`s | variadic `Iterable`s | a single `Iterable`              |
| `__setitem__`                                                                          | `TypeError` | `TypeError`          | `AttributeError`     | `NotImplementedError`            |

### SortedDict/SortedKeyDict

| Method       | ABC                 | builtin         | sortedcontainers | pyochain                  |
| ------------ | ------------------- | --------------- | ---------------- | ------------------------- |
| `fromkeys`   | —                   | `fromkeys`      | `fromkeys`       | `AttributeError`[^2]      |
| `iloc`       | —                   | —               | deprecated       | `AttributeError` → `keys` |
| `pop`        | positional-only[^1] | positional-only | accepts keywords | positional-only           |
| `setdefault` | positional-only[^1] | positional-only | accepts keywords | positional-only           |

[^1]: As declared by the `typeshed` stubs. At runtime, the `collections.abc` implementations also accept these arguments as keywords.

[^2]: The mappings protocol don't support this method, who's specific to `builtins::dict`. You can replace it by the equivalent iterators:

```python
from pyochain.builtins import Seq
from pyochain.collections import StableSet
from pyochain.collections.sorted import SortedDict
import sortedcontainers as sc

data = Seq("a", "b", "c")
val = 1
pyo_dct = data.iter().map(lambda k: (k, val)).collect(SortedDict)
sorted_dct = sc.SortedDict.fromkeys(data, val)
builtin_dct = dict.fromkeys(data, val)
assert pyo_dct == sorted_dct == builtin_dct == SortedDict((k, 1) for k in data)
```

## Thread safety

The classes are **thread-safe** by design, and can be used concurrently in no-GIL Python builds, multi-threaded applications, or even in Pyo3 extensions.

`sortedcontainers` is **not** thread-safe, and [doesn't plan to support it, see the related issue](https://github.com/grantjenks/python-sortedcontainers/issues/105). Currently, using `sortedcontainers` in a multi-threaded application may lead to incoherent results or runtime errors (like the second comment in the aforementioned issue).

`pyochain` explicitly compiles and provides wheels for `3.14t` and later.

See below for more details on the design and implementation of thread safety in `pyochain`, and the edge cases that are not supported.

### Behavior

An operation on a collection can either be a **read** (`__contains__`, `__getitem__`, `.index()`, ...) or a **write** (`.append()`, `.update()`, ...).

If an operation is currently running, and another piece of code tries to access the same collection, it will be considered a **new operation**.

It can come from:

- The same thread, by the Python code that `pyochain` calls during the operation: `__lt__`, `__eq__` and `__hash__` of the elements, the key function, ...
- Another thread, by any code.

In these situations, both operations can either be executed immediately (**parallel** execution), one after the other (**sequential** execution), or hang forever (**deadlock**).

Note that in the same thread, the current operation will be stopped by the new one, and will wait for the latter to finish before resuming.

In multi-thread, it's the opposite: the new operation waits for the current one to finish.

In other words: single-thread -> new takes priority, multi-thread -> current takes priority.

#### Summary table

| Current operation | New operation | From the same thread | From another thread |
| ----------------- | ------------- | -------------------- | ------------------- |
| read              | read          | sequential           | parallel            |
| read              | write         | **deadlock**         | sequential          |
| write             | read          | **deadlock**         | sequential          |
| write             | write         | **deadlock**         | sequential          |

For deadlock situations, see the sections below for examples of unsupported edge cases.

### Design

Every collection is guarded by a read-write lock, using [`parking_lot::RwLock`](https://docs.rs/parking_lot/latest/parking_lot/type.RwLock.html).

This means that reads run concurrently and writes are exclusive, or, in other words, **multiple threads can read the same collection at the same time, but only one thread can write to it at a time**.

For convenience, a few common deadlock situations are explicitly handled by `pyochain` (but not all of them, see section below).

For example, an `Iterator` reading a collection while the latter is being modified will work (which would deadlock otherwise, even in single-threaded applications!)

```python
from pyochain.collections.sorted import SortedList

sl = SortedList([1, 2, 3])
sl.extend(x for x in (3, 4) if x not in sl)
assert sl == [1, 2, 3, 4]
```

### Unsupported edge cases

**TLDR**: Avoid code like `x = SortedSet[T](...)` where `T.__lt__()/T.__hash__()` reads `x`.

---

`pyochain` doesn't plan to support every case of potential deadlock situations, especially the ones who would entail trade-offs in performance and code complexity for the common case, and are, by the maintainer's opinion, poor design choices in the first place.

Performance for common case over convenience in rare cases is, and will stay, the design philosophy of `pyochain`, and it's also why, for example, code accessing a collection while modifying it will deadlock instead of raising runtime errors.

#### Example with key function

```python
import sortedcontainers as sc
from pyochain.collections.sorted import SortedKeySet

MAX_SIZE = 100


def key(x: int) -> int:
    if len(REGISTRY) >= MAX_SIZE:
        raise OverflowError("registry is full")
    return x


REGISTRY = sc.SortedSet(key=key)
REGISTRY.add(5)
REGISTRY.add(3)
assert REGISTRY == {3, 5}

# deadlock: `key` reads `REGISTRY` while `add` modifies it
# REGISTRY = SortedKeySet(key)
# REGISTRY.add(5)
```

The same applies to `__lt__`, `__eq__` and `__hash__` of the elements: they are called by `pyochain` during the operation, so they must not access the collection either.

## Performance

Speed of `pyochain::SortedList` relative to `sortedcontainers::SortedList`, on integers, by number of items (higher is better, below 1x is slower).

Exhaustive numbers will be provided in the future, but here are some highlights:

| Operation                              | 100  | 1k    | 10k   | 100k  | 1M    |
| -------------------------------------- | ---- | ----- | ----- | ----- | ----- |
| `sl[i]`                                | 5.6x | 5.9x  | 13.4x | 18.1x | 14.9x |
| `del sl[a:b]`, 1/16 of the list        | 21x  | 47x   | 149x  | 257x  | 336x  |
| `del sl[a:b]`, half of the list        | 20x  | 3.4x  | 2.9x  | 3.7x  | 6.1x  |
| `pop()`                                | 1.8x | 3.4x  | 4.3x  | 4.1x  | 4.2x  |
| `append` (`add` in `sortedcontainers`) | 2.1x | 2.5x  | 2.5x  | 1.1x  | 1.1x  |
| Creation from shuffled data            | 1.7x | 1.4x  | 3.6x  | 4.0x  | 2.2x  |
| Creation from sorted data              | 1.7x | 1.8x  | 2.0x  | 2.1x  | 1.4x  |
| Creation from 3 chunks of sorted data  | 1.3x | 0.69x | 0.74x | 0.57x | 1.11x |

Measured on Windows with CPython 3.13.

You can run them yourself with the `benchmarks/test_sorted` scripts, and compare the results with your own machine.

See the contributing guide to set up the repo locally, and then run `uv run -m benchmarks --help` for more information.

## Implementation details

The core algorithms and overall implementation are mostly identical to `sortedcontainers`, with the same memory layout and performance characteristics regarding operations complexity.

To be honest, I simply copy-pasted the original code, adapted it to `pyochain` pure python wrappers, and then once that was fully typed, copy-pasted this code into Rust, making fixes until it compiled.

However, a few algorithms have been improved when possible, and the actual abstraction layers have nothing in common with the original code.

Note that this is subject to change, as the fact that we have "compiled speed" everywhere allows us to further optimize things because we don't depend on C "building blocks" to keep performance reasonable.

### Sorting algorithms

Python's `list.sort` uses `timsort`, while Rust's stable sort uses `driftsort`.

This explains why the creation speed-ups [above](#performance) depend on how the data is initially ordered.

### Index of SortedList

`SortedList::_index` is always updated, instead of being lazily constructed when necessary.

This means that read-only operations like `__getitem__` don't implicitly mutate the collection.

It also means that `SortedList::len` doesn't exist anymore as a manually maintained attribute, but is instead simply the value of the first element of the `_index` tree.

### Iterators

To maximize performance, `Iterator`s have different implementations depending on how the interpreter supports the GIL.

On "normal" builds, it skips the "unwrapping" of the locks wrapping the collections, and directly accesses raw pointers to get the next item.

On no-GIL builds, it uses the `RwLock` read guard, which entails some overhead at each `__next__` call.
