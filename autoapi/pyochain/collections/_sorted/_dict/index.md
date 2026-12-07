# `pyochain.collections._sorted._dict`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedDict` |  |
| `SortedDict` | Sorted dict is a `MutableMapping` whose keys are maintained in sorted order. |
| `SortedKeyDict` | Sorted dict with key-function for sorting keys. |

## `BaseSortedDict`

Bases: `PyoMutableMapping[K, V]`, `SortedCollection[K]`, `PyoReversible[K]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._mappings.PyoMapping --> pyochain.abc._mappings.PyoMutableMapping
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._mappings.PyoMapping
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.collections._sorted._dict.BaseSortedDict href "" "pyochain.collections._sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__delitem__` | Remove item from sorted dict identified by `key`. |
| `__iter__` | Return an iterator over the keys of the sorted dict. |
| `__reversed__` | Return a reverse iterator over the keys of the sorted dict. |
| `__setitem__` | Store item in sorted dict with `key` and corresponding `value`. |
| `from_keys` | Return a new `SortedDict` initialized from *iterable* and *value*. |
| `copy` | Return a shallow copy of the sorted dict. |
| `clear` | Remove all items from sorted dict. |
| `keys` | Return new sorted keys view of the sorted dict's keys. |
| `items` | Return new sorted items view of the sorted dict's items. |
| `values` | Return new sorted values view of the sorted dict's values. |
| `pop` | Remove and return value for item identified by `key`. |
| `popitem` | Remove and return `(key, value)` pair at `index` from sorted dict. |
| `peekitem` | Return `(key, value)` pair at `index` in sorted dict. |
| `setdefault` | Return value for item identified by `key` in sorted dict. |
| `update` | In-place update sorted dict with items from `args` and `kwargs`. |

### `__delitem__(key: K) -> None`

Remove item from sorted dict identified by `key`.

`sd.__delitem__(key)` \<==\> `del sd[key]`

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | `key` for item lookup | *required* |

Examples:

```
import pytest
from pyochain.collections import SortedDict

sd = SortedDict(a=1, b=2, c=3)
del sd["b"]
assert sd == SortedDict(a=1, c=3)
with pytest.raises(KeyError):
    del sd["z"]
```

### `__iter__() -> PyoIterator[K]`

Return an iterator over the keys of the sorted dict.

`sd.__iter__()` \<==\> `iter(sd)`

Iterating the sorted dict while adding or deleting items may raise a :exc:`RuntimeError` or fail to iterate over all keys.

### `__reversed__() -> PyoIterator[K]`

Return a reverse iterator over the keys of the sorted dict.

`sd.__reversed__()` \<==\> `reversed(sd)`

Iterating the sorted dict while adding or deleting items may raise a :exc:`RuntimeError` or fail to iterate over all keys.

### `__setitem__(key: K, value: V) -> None`

Store item in sorted dict with `key` and corresponding `value`.

`sd.__setitem__(key, value)` \<==\> `sd[key] = value`

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | key for item | *required* |
| `value` | `V` | value for item | *required* |

Examples:

```
from pyochain.collections import SortedDict

sd = SortedDict()
sd["c"] = 3
sd["a"] = 1
sd["b"] = 2
assert sd == SortedDict(a=1, b=2, c=3)
```

### `from_keys[OT: SupportsHashableAndRichComparison, S](iterable: Iterable[OT], value: S | None = None) -> SortedDict[OT, S | Any | None]`

```
from_keys[OT: SupportsHashableAndRichComparison](
    iterable: Iterable[OT], value: None = None
) -> SortedDict[OT, Any | None]
```

```
from_keys[OT: SupportsHashableAndRichComparison, S](
    iterable: Iterable[OT], value: S
) -> SortedDict[OT, S]
```

Return a new `SortedDict` initialized from *iterable* and *value*.

Items in the sorted dict have keys from *iterable* and values equal to *value*.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[OT]` | keys for items | *required* |
| `value` | `S \| None` | value for items (default None) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `SortedDict[OT, S \| Any \| None]` | new sorted dict |

### `copy() -> Self`

Return a shallow copy of the sorted dict.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted dict |

### `clear() -> None`

Remove all items from sorted dict.

Runtime complexity: `O(n)`

### `keys() -> SortedKeysView[K]`

Return new sorted keys view of the sorted dict's keys.

See :class:`SortedKeysView` for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedKeysView[K]` | new sorted keys view |

### `items() -> SortedItemsView[K, V]`

Return new sorted items view of the sorted dict's items.

See :class:`SortedItemsView` for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedItemsView[K, V]` | new sorted items view |

### `values() -> SortedValuesView[V]`

Return new sorted values view of the sorted dict's values.

Note that the values view is sorted by key.

See :class:`SortedValuesView` for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedValuesView[V]` | new sorted values view |

### `pop[T](key: K, default: T = ...) -> V | T`

```
pop(key: K) -> V
```

```
pop(key: K, /, default: V) -> V
```

```
pop[T](key: K, /, default: T) -> V | T
```

Remove and return value for item identified by `key`.

If the `key` is not found then return `default` if given. If `default` is not given then raise :exc:`KeyError`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | `key` for item | *required* |
| `default` | `T` | `default` value if key not found (optional) | `...` |

Returns:

| Type | Description |
| --- | --- |
| `V \| T` | value for item |

Examples:

```
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
assert sd.pop("c") == 3
assert sd.pop("z", 26) == 26
with pytest.raises(KeyError):
    sd.pop("y")
```

### `popitem(index: int = -1) -> tuple[K, V]`

Remove and return `(key, value)` pair at `index` from sorted dict.

Optional argument `index` defaults to -1, the last item in the sorted dict.

Specify `index=0` for the first item in the sorted dict.

If the sorted dict is empty, raises :exc:`KeyError`.

If the `index` is out of range, raises :exc:`IndexError`.

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | `index` of item (default -1) | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `tuple[K, V]` | key and value pair |

Examples:

```
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
assert sd.popitem() == ("c", 3)
assert sd.popitem(0) == ("a", 1)
with pytest.raises(IndexError):
    sd.popitem(100)
```

### `peekitem(index: int = -1) -> tuple[K, V]`

Return `(key, value)` pair at `index` in sorted dict.

Optional argument `index` defaults to -1, the last item in the sorted dict. Specify `index=0` for the first item in the sorted dict.

Unlike :func:`SortedDict.popitem`, the sorted dict is not modified.

If the `index` is out of range, raises :exc:`IndexError`.

Runtime complexity: `O(log(n))` Args: index (int): index of item (default -1)

Returns:

| Type | Description |
| --- | --- |
| `tuple[K, V]` | key and value pair |

Examples:

```
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
assert sd.peekitem() == ("c", 3)
assert sd.peekitem(0) == ("a", 1)
with pytest.raises(IndexError):
    sd.peekitem(100)
```

### `setdefault[T](key: K, default: V | T | None = None) -> V | T | None`

```
setdefault[T](key: K, default: None = None) -> T | None
```

```
setdefault(key: K, default: V) -> V
```

Return value for item identified by `key` in sorted dict.

If `key` is in the sorted dict then return its value.

If `key` is not in the sorted dict then insert `key` with value `default` and return `default`.

Optional argument `default` defaults to none.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | key for item | *required* |
| `default` | `V \| T \| None` | value for item (default None) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `V \| T \| None` | value for item identified by `key` |

Examples:

```
from pyochain.collections import SortedDict

sd = SortedDict()
assert sd.setdefault("a", 1) == 1
assert sd.setdefault("a", 10) == 1
assert sd == SortedDict(a=1)
```

### `update(m: SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]] = (), /, **kwargs: V) -> None`

```
update(m: SupportsKeysAndGetItem[K, V]) -> None
```

```
update(
    m: SupportsKeysAndGetItem[str, V], /, **kwargs: V
) -> None
```

```
update(m: Iterable[tuple[K, V]]) -> None
```

```
update(m: Iterable[tuple[str, V]], /, **kwargs: V) -> None
```

```
update(**kwargs: V) -> None
```

In-place update sorted dict with items from `args` and `kwargs`.

Overwrites existing items.

Optional arguments `args` and `kwargs` may be:

- a `Mapping` object
- an `Iterable` of pairs
- keyword arguments of value `V`, converting to a `dict[str, V]`.

See :func:`SortedDict.__init__` for details.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `m` | `SupportsKeysAndGetItem[K, V] \| Iterable[tuple[K, V]]` | mapping or iterable of pairs | `()` |
| `**kwargs` | `V` | keyword arguments mapping | `{}` |

## `SortedDict`

Bases: `BaseSortedDict[K, V]`

```

              flowchart TD
              pyochain.collections._sorted._dict.SortedDict[SortedDict]
              pyochain.collections._sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections._sorted._dict.SortedDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._mappings.PyoMapping --> pyochain.abc._mappings.PyoMutableMapping
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._mappings.PyoMapping
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                






              click pyochain.collections._sorted._dict.SortedDict href "" "pyochain.collections._sorted._dict.SortedDict"
              click pyochain.collections._sorted._dict.BaseSortedDict href "" "pyochain.collections._sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted dict is a `MutableMapping` whose keys are maintained in sorted order.

The design of sorted dict is simple: a `SortedDict` uses an internal `dict` to store items and maintains a sorted list of keys.

Sorted dict keys must be hashable and comparable.

The hash and total ordering of keys must not change while they are stored in the sorted dict.

Sorted dicts may only be compared for equality and inequality.

Optional iterable argument provides an initial sequence of pairs to initialize the sorted dict.

Each pair in the sequence defines the key and corresponding value.

If a key is seen more than once, the last value associated with it is stored in the new sorted dict.

Optional mapping argument provides an initial mapping of items to initialize the sorted dict.

If keyword arguments are given, the keywords themselves, with their associated values, are added as items to the dictionary.

If a key is specified both in the positional argument and as a keyword argument, the value associated with the keyword is stored in the `SortedDict`.

Sorted dict keys must be hashable, per the requirement for Python's `dict`.

Keys must also be comparable, per the requirement for sorted lists.

```
from pyochain.collections import SortedDict

d = {"a": 1, "b": 2}

assert SortedDict([("a", 1), ("b", 2)]) == d
assert SortedDict({"a": 1, "b": 2}) == d
assert SortedDict(a=1, b=2) == d
```

## `SortedKeyDict`

Bases: `BaseSortedDict[K, V]`, `KeyedCollection[K, OT]`

```

              flowchart TD
              pyochain.collections._sorted._dict.SortedKeyDict[SortedKeyDict]
              pyochain.collections._sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections._sorted._dict.SortedKeyDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._mappings.PyoMapping --> pyochain.abc._mappings.PyoMutableMapping
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._mappings.PyoMapping
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections._sorted._dict.SortedKeyDict
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections._sorted._dict.SortedKeyDict href "" "pyochain.collections._sorted._dict.SortedKeyDict"
              click pyochain.collections._sorted._dict.BaseSortedDict href "" "pyochain.collections._sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted dict with key-function for sorting keys.

*key* argument defines a `Callable` that, like the `key` argument to the built-in `sorted` function, extracts a comparison key from each dictionary key.

The key-function argument must be provided as a positional argument and must come before all other arguments.

Optional *iterable* argument provides an initial `Iterable` of pairs to initialize the sorted dict.

Each pair in the `Iterable` defines the key and corresponding value.

If a key is seen more than once, the last value associated with it is stored in the new sorted dict.

Optional mapping argument provides an initial mapping of items to initialize the sorted dict.

If keyword arguments are given, the keywords themselves, with their associated values, are added as items to the dictionary.

If a key is specified both in the positional argument and as a keyword argument, the value associated with the keyword is stored in the sorted dict.

Sorted dict keys must be hashable, per the requirement for Python's dictionaries.

The result of the key-function must also be comparable, per the requirement for sorted lists.

```
from pyochain.collections import SortedDict

d = {"alpha": 1, "beta": 2}
assert SortedDict([("alpha", 1), ("beta", 2)]) == d
assert SortedDict({"alpha": 1, "beta": 2}) == d
assert SortedDict(alpha=1, beta=2) == d
```
