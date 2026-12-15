# Migrating from sortedcontainers to pyochain

This document provides guidance on how to migrate from the `sortedcontainers` library to `pyochain`.

The main takeaways are:

- Use composition instead of heritance or monkey-patching
- Expect more conformance to python `collections::abc` protocols
- Massive performance improvements (see benchmarks)
- Full interop with the rest of pyochain library
- Full type-checking support
- Python 3.13 >= support. HOWEVER, older versions are not supported.

## General

- Classes are frozen, meaning that dynamically changing the class at runtime with things such as `__setattr__`, `__delattr__`, and `__dict__` will raise runtime errors.
- Heritance is **NOT** supported, all classes are marked as `typing::final`, and will raise runtime errors if you try to inherit from them.
- No heritance relationships between the "concrete" sorted classes: `SortedKeyList` is not a subclass of `SortedList`.
- No class herit from python built-in types: `SortedDict` is not a subclass of `dict`, and `SortedSet` is not a subclass of `set`.
- Base classes/protocols who are type-checking only construct, such a `BaseSortedCollection`, are provided for duck-typing, if needed, and also allow to avoid duplicating the documentation.
- All private methods and attributes (those starting with `_`) are not accessible from Python, and are implementation details living in rust.
- `load` is fully private and can not be accessed from Python. You can however change the load factor by calling `reset` with a new value. If the provided `int` is less than 1, a value error will be raised at runtime. Note that passing a load of `0` will also crash the original `sortedcontainers`, but with more obscure errors due to downstream incorrect internal state.
- All classes are explicit: There's no implicit dynamic dispatch from a `SortedList` to a `SortedKeyList` if a `key` is provided. `SortedKeySet` and `SortedKeyDict` are also not "hidden".
- Method aliases, such as `bisect` for `bisect_left`, are not provided.
- Mutability and iteration edge cases are a bit different. Expect `pyochain::SortedList` to be closer to python `list` than `sortedcontainers::SortedList` in some cases. Tests at `tests/test_sorted` demonstrate the differences.
- `SortedKeyList` and `SortedKeySet` constructor arguments order is flipped: They take the `key` argument first, and the `iterable` second. The `key` must be provided explicitly as a _positional-only_ argument, instead of defaulting to an identity function (`SortedKeyList`) or to `None` (`SortedKeySet`).
- `SortedKeyList`, `SortedKeySet` and `SortedKeyDict` do not expose their `key` attribute anymore, as this is an implementation detail.
- Instances can not be pickled (hence not deep-copied with `copy.deepcopy`), nor weakly referenced.
- `irange`, `irange_key`, and `islice` _reverse_ argument does not exist anymore. Instead, call the `rev` method on the returned `DoubleEndedIterator` to reverse the iteration order. Calling it again will restore the original order.

## By classes

The following subsections provide a comparison of the `sortedcontainers`, `pyochain`, `builtins` and `ABCs` protocols APIs for each of the main sorted collection classes.

### SortedList/SortedKeyList

- `DEFAULT_LOAD_FACTOR` is not exposed anymore.

| Method                  | ABC                  | builtin              | sortedcontainers                                | pyochain                                      |
| ----------------------- | -------------------- | -------------------- | ----------------------------------------------- | --------------------------------------------- |
| `add`                   | —                    | —                    | inserts in sorted order                         | `AttributeError` → `append`                   |
| `append`                | appends at the end   | appends at the end   | `NotImplementedError` → `add`                   | inserts in sorted order                       |
| `insert`                | inserts at `index`   | inserts at `index`   | `NotImplementedError` → `add`                   | ignores `index`, forwards `value` to `append` |
| `update`                | —                    | —                    | inserts in sorted order                         | `AttributeError` → `extend`                   |
| `extend`                | appends at the end   | appends at the end   | `NotImplementedError` → `update`                | inserts in sorted order                       |
| `__getitem__` (slicing) | `Sequence`           | `list`               | `list`                                          | `Vec`                                         |
| `__setitem__`           | replaces element `i` | replaces element `i` | `NotImplementedError` → `__delitem__` and `add` | removes `i`, then inserts `v` in sorted order |
| `__setitem__` (slicing) | replaces the slice   | replaces the slice   | `NotImplementedError` → `__delitem__` and `add` | `TypeError`                                   |
| `reverse`               | reverses in place    | reverses in place    | `NotImplementedError` → `__reversed__`          | `NotImplementedError` → `rev`/`__reversed__`  |
| `index`                 | positional-only[^1]  | positional-only      | accepts keywords                                | positional-only                               |

### SortedSet/SortedKeySet

- The underlying `set` is not exposed. Compare, test membership or apply set operations on the sorted set directly.

| Method                                                                                 | ABC         | builtin              | sortedcontainers     | pyochain                         |
| -------------------------------------------------------------------------------------- | ----------- | -------------------- | -------------------- | -------------------------------- |
| `issubset`                                                                             | —           | `issubset`           | `issubset`           | `AttributeError` → `is_subset`   |
| `issuperset`                                                                           | —           | `issuperset`         | `issuperset`         | `AttributeError` → `is_superset` |
| `union`/`intersection`/`difference`/`update`/`intersection_update`/`difference_update` | —           | variadic `Iterable`s | variadic `Iterable`s | a single `Iterable`              |
| `__getitem__` (slicing)                                                                | —           | —                    | `list`               | `Vec`                            |
| `__setitem__`                                                                          | `TypeError` | `TypeError`          | `AttributeError`     | `NotImplementedError`            |
| `index`                                                                                | —           | —                    | accepts keywords     | positional-only                  |

### SortedDict/SortedKeyDict

| Method                                          | ABC                 | builtin         | sortedcontainers | pyochain                  |
| ----------------------------------------------- | ------------------- | --------------- | ---------------- | ------------------------- |
| `fromkeys`                                      | —                   | `fromkeys`      | `fromkeys`       | `AttributeError`[^2]      |
| `iloc`                                          | —                   | —               | deprecated       | `AttributeError` → `keys` |
| `index`                                         | —                   | —               | accepts keywords | positional-only           |
| `pop`                                           | positional-only[^1] | positional-only | accepts keywords | positional-only           |
| `setdefault`                                    | positional-only[^1] | positional-only | accepts keywords | positional-only           |
| `keys`/`values`/`items` `__getitem__` (slicing) | —                   | —               | `list`           | `Vec`                     |

[^1]: As declared by the `typeshed` stubs. At runtime, the `collections.abc` implementations also accept these arguments as keywords.

[^2]: The mappings protocol don't support this method, who's specific to `builtins::dict`. You can replace it by the equivalent iterators:

```python
from pyochain import Seq
from pyochain.collections import SortedDict, StableSet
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

This also implies that a collection can't be read by the thread that is modifying it, and vice-versa.

If this is not respected, the program will deadlock, and the runtime will hang forever.

For convenience, a few common situations like those are explicitly handled by `pyochain` (but not all of them, see section below).

For example, an `Iterator` reading a collection while the latter is being modified will work (which would deadlock otherwise, even in single-threaded applications!)

```python
from pyochain.collections import SortedList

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
from pyochain.collections import SortedKeyList

MAX_SIZE = 100


def key(x: int) -> int:
    if len(REGISTRY) >= MAX_SIZE:
        raise OverflowError("registry is full")
    return x


REGISTRY = sc.SortedKeyList(key=key)
REGISTRY.add(5)
REGISTRY.add(3)
assert REGISTRY == [3, 5]

# deadlock: `key` reads `REGISTRY` while `append` modifies it
# REGISTRY = SortedKeyList(key)
# REGISTRY.append(5)
```

The same applies to `__lt__`, `__eq__` and `__hash__` of the elements: they are called by `pyochain` during the operation, so they must not access the collection either.

## Implementation details

### Index of SortedList

`SortedList::_index` is always updated, instead of being lazily constructed when necessary.

This means that read-only operations like `__getitem__` don't implicitly mutate the collection.

It also means that `SortedList::len` doesn't exist anymore as a manually maintained attribute, but is instead simply the value of the first element of the `_index` tree.

### Iterators

To maximize performance, `Iterator`s have different implementations depending on how the interpreter supports the GIL.

On "normal" builds, it skips the "unwrapping" of the locks wrapping the collections, and directly accesses raw pointers to get the next item.

On no-GIL builds, it uses the `RwLock` read guard, which entails some overhead at each `__next__` call.
