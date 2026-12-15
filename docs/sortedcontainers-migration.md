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
- Mutability and iteration edge cases are a bit different. Expect `pyochain::SortedList` to be closer to python `list` than `sortedcontainers::SortedList` in some cases. Tests at [tests\test_sorted] demonstrate the differences.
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

Every collection is guarded by a read-write lock: reads run concurrently, writes are exclusive.

They can be shared between threads without external locking.

Free-threaded builds (`3.14t` and later) are supported, and wheels are provided for them.

Iterators take the read lock on each step, so iterating while another thread writes is safe.

In-place updates (`extend`, `update`, `|=`, ...) hold the write lock while consuming their argument.

If that argument reads the same collection, the call hangs forever, where `sortedcontainers` and equivalents `builtins` accept it.

Collect the argument into a new collection first, then pass it to the update method.

```python
from pyochain import Seq
from pyochain.collections import SortedDict, SortedList

new = Seq(3, 4)
sl = SortedList((1, 2, 3))
sd = SortedDict({1: 1, 2: 2})
# Without the `collect` calls, this code would hang forever.
sl.extend(new.iter().filter(lambda x: x not in sl).collect(Seq))
assert sl == (1, 2, 3, 4)
sd.update(sd.items().iter().map_star(lambda k, v: (k, v * 2)).collect(Seq))
assert sd == {1: 2, 2: 4}
```

## Implementation details

### Index of SortedList

`SortedList::_index` is always updated, instead of being lazily constructed when necessary.

This means that read-only operations like `__getitem__` don't implicitly mutate the collection.

It also means that `SortedList::len` doesn't exist anymore as a manually maintained attribute, but is instead simply the value of the first element of the `_index` tree.
