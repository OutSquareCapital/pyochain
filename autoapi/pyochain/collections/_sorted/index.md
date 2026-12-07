# `pyochain.collections._sorted`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedListSet` |  |
| `BaseSortedDict` |  |
| `SortedDict` | Sorted dict is a `MutableMapping` whose keys are maintained in sorted order. |
| `SortedKeyDict` | Sorted dict with key-function for sorting keys. |
| `SortedKeyList` | a `MutableSequence` that maintains its values in sorted order based on a key function. |
| `SortedKeySet` |  |
| `BaseSortedList` |  |
| `SortedList` | Sorted list is a sorted `MutableSequence`. |
| `BaseSortedSet` |  |
| `SortedSet` | Sorted set is a `MutableSet` whose values are maintained in sorted order. |
| `SortedItemsView` | Sorted items view is a dynamic view of the sorted dict's items. |
| `SortedKeysView` | Sorted keys view is a dynamic view of the sorted dict's keys. |
| `SortedValuesView` | Sorted values view is a dynamic view of the sorted dict's values. |

## `BaseSortedListSet`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted.BaseSortedListSet
                


              click pyochain.collections._sorted.BaseSortedListSet href "" "pyochain.collections._sorted.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `discard` | Remove `value` from the `SortedCollection` if it is a member. |
| `remove` | Remove `value` from the `SortedCollection`. |
| `copy` | Return a shallow copy of the `SortedCollection`. |

### `discard(value: T) -> None`

Remove `value` from the `SortedCollection` if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to discard from sorted-key list | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
sl.discard(5)
sl.discard(0)
assert sl == [1, 2, 3, 4]

skl = SortedKeyList(neg, [5, 4, 3, 2, 1])
skl.discard(1)
skl.discard(0)
assert skl == [5, 4, 3, 2]
```

### `remove(value: T) -> None`

Remove `value` from the `SortedCollection`.

`value` must be a member.

If `value` is not a member, raise ValueError.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to remove from the `SortedCollection` | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | if `value` is not in the `SortedCollection` |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
sl.remove(5)
assert sl == [1, 2, 3, 4]
try:
    sl.remove(0)
except ValueError as e:
    assert str(e) == "0 not in list"
skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
skl.remove(5)
assert skl == [4, 3, 2, 1]

try:
    skl.remove(0)
except ValueError as e:
    assert str(e) == "0 not in list"
```

### `copy() -> Self`

Return a shallow copy of the `SortedCollection`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted-key list |

## `BaseSortedDict`

Bases: `PyoMutableMapping[K, V]`, `SortedCollection[K]`, `PyoReversible[K]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted.BaseSortedDict[BaseSortedDict]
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

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections._sorted.BaseSortedDict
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
                




                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections._sorted.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.collections._sorted.BaseSortedDict href "" "pyochain.collections._sorted.BaseSortedDict"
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
              pyochain.collections._sorted.SortedDict[SortedDict]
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

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections._sorted.SortedDict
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
                






              click pyochain.collections._sorted.SortedDict href "" "pyochain.collections._sorted.SortedDict"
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
              pyochain.collections._sorted.SortedKeyDict[SortedKeyDict]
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

                              pyochain.collections._sorted._dict.BaseSortedDict --> pyochain.collections._sorted.SortedKeyDict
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
                




                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections._sorted.SortedKeyDict
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections._sorted.SortedKeyDict href "" "pyochain.collections._sorted.SortedKeyDict"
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

## `SortedKeyList`

Bases: `BaseSortedList[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections._sorted.SortedKeyList[SortedKeyList]
              pyochain.collections._sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoMutableSequence[PyoMutableSequence]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._list.BaseSortedList --> pyochain.collections._sorted.SortedKeyList
                                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.abc._sequences.PyoSequence --> pyochain.abc._sequences.PyoMutableSequence
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                





                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections._sorted.SortedKeyList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections._sorted.SortedKeyList href "" "pyochain.collections._sorted.SortedKeyList"
              click pyochain.collections._sorted._list.BaseSortedList href "" "pyochain.collections._sorted._list.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoMutableSequence href "" "pyochain.abc._sequences.PyoMutableSequence"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

a `MutableSequence` that maintains its values in sorted order based on a key function.

The sorted-key list maintains values in comparison order based on the result of a key function applied to every value.

Optional `iterable` argument provides an initial iterable of values to initialize the sorted-key list.

`key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Runtime complexity: `O(n*log(n))`

```
from pyochain.collections import SortedKeyList
from operator import neg

skl = SortedKeyList(neg)
assert repr(skl) == "SortedKeyList(<built-in function neg>, [])"
skl = SortedKeyList(neg, [3, 1, 2])
assert repr(skl) == "SortedKeyList(<built-in function neg>, [3, 2, 1])"
```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new sorted-key list. |

### `__new__(key: KeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new sorted-key list.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `KeyFunc[T, OT]` | function used to extract comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | initial values (optional) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted-key list |

## `SortedKeySet`

Bases: `BaseSortedSet[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections._sorted.SortedKeySet[SortedKeySet]
              pyochain.collections._sorted._set.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._set.BaseSortedSet --> pyochain.collections._sorted.SortedKeySet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.abc._set.PyoSet --> pyochain.abc._mutable_set.PyoMutableSet
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                


                pyochain.collections._sorted._core.KeyedCollection --> pyochain.collections._sorted.SortedKeySet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.KeyedCollection
                



              click pyochain.collections._sorted.SortedKeySet href "" "pyochain.collections._sorted.SortedKeySet"
              click pyochain.collections._sorted._set.BaseSortedSet href "" "pyochain.collections._sorted._set.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.KeyedCollection href "" "pyochain.collections._sorted._core.KeyedCollection"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Initialize sorted set instance based on a key function. |

### `__new__(key: SetKeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Initialize sorted set instance based on a key function.

Optional *iterable* argument provides an initial iterable of values to initialize the sorted key set.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `SetKeyFunc[T, OT]` | function used to extract comparison key | *required* |
| `iterable` | `Iterable[T] \| None` | initial values (optional) | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted-key set |

Examples:

```
from pyochain.collections import SortedKeySet
from operator import neg

ss = SortedKeySet(neg, [3, 1, 2, 5, 4])
assert repr(ss) == "SortedKeySet(<built-in function neg>, [5, 4, 3, 2, 1])"
```

## `BaseSortedList`

Bases: `BaseSortedListSet[T]`, `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoMutableSequence[PyoMutableSequence]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted.BaseSortedList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._sorted.BaseSortedList
                                pyochain.abc._sequences.PyoSequence --> pyochain.abc._sequences.PyoMutableSequence
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                






              click pyochain.collections._sorted.BaseSortedList href "" "pyochain.collections._sorted.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoMutableSequence href "" "pyochain.abc._sequences.PyoMutableSequence"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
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
| `__add__` | Return new sorted list containing all values in both sequences. |
| `__mul__` | Return new sorted list with `num` shallow copies of values. |
| `__iter__` | Return an iterator over the sorted list. |
| `__contains__` | Return true if `value` is an element of the sorted list. |
| `__eq__` | Return `True` if and only if sorted list is equal to `other`. |
| `__ne__` | Return `True` if and only if sorted list is not equal to `other`. |
| `__lt__` | Return `True` if and only if sorted list is less than `other`. |
| `__gt__` | Return `True` if and only if sorted list is greater than `other`. |
| `__le__` | Return `True` if and only if sorted list is less than or equal to `other`. |
| `__ge__` | Return `True` if and only if sorted list is greater than or equal to `other`. |
| `__delitem__` | Remove value at `index` from sorted list. |
| `__len__` | Return the size of the sorted list. |
| `__getitem__` | Lookup value at `index` in sorted list. |
| `__iadd__` | In-place update of the sorted list with values from `other`. |
| `__imul__` | In-place update of the sorted list with `num` shallow copies of values. |
| `__reversed__` | Return a reverse iterator over the sorted list. |
| `__setitem__` | Delete the element at `index` and add *value* to the sorted list. |
| `append` | Add `value` to the `SortedList`. |
| `count` | Return number of occurrences of `value` in the sorted list. |
| `insert` | Add `value` to the `SortedList`. Prefer using `append` instead. |
| `pop` | Remove and return value at `index` in sorted list. |
| `extend` | Add all the values from *iterable* to the `BaseSortedList`. |
| `reverse` | Warning: raise not-implemented error. |

### `__add__(other: Iterable[T]) -> Self`

Return new sorted list containing all values in both sequences.

`sl.__add__(other)` \<==\> `sl + other`

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | other iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl1 = SortedList("bat")
sl2 = SortedList("cat")
added = sl1 + sl2
assert added == SortedList(["a", "a", "b", "c", "t", "t"])

skl1 = SortedKeyList(neg, [5, 4, 3])
skl2 = SortedKeyList(neg, [2, 1, 0])
new = skl1 + skl2
assert new == [5, 4, 3, 2, 1, 0]
```

### `__mul__(num: int) -> Self`

Return new sorted list with `num` shallow copies of values.

`sl.__mul__(num)` \<==\> `sl * num`

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | count of shallow copies | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList("abc")
new = sl * 3
assert new == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])

skl = SortedKeyList(neg, [3, 2, 1])
new = skl * 2
assert new == [3, 3, 2, 2, 1, 1]
```

### `__iter__() -> PyoIterator[T]`

Return an iterator over the sorted list.

`sl.__iter__()` \<==\> `iter(sl)`

Iterating the `BaseSortedList` while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `__contains__(value: object) -> bool`

Return true if `value` is an element of the sorted list.

`sl.__contains__(value)` \<==\> `value in sl`

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | search for value in sorted list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` in sorted list. |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 3, 4, 5])
assert 3 in sl

skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
assert 3 in skl
```

### `__eq__(other: object) -> bool`

Return `True` if and only if sorted list is equal to `other`.

`sl.__eq__(other)` \<==\> `sl == other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | true if sorted list is equal to `other` |

### `__ne__(other: object) -> bool`

Return `True` if and only if sorted list is not equal to `other`.

`sl.__ne__(other)` \<==\> `sl != other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if sorted list is not equal to `other` |

### `__lt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is less than `other`.

`sl.__lt__(other)` \<==\> `sl < other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns: NotImplementedType | bool: `True` if sorted list is less than `other`

### `__gt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is greater than `other`.

`sl.__gt__(other)` \<==\> `sl > other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is greater than `other` |

### `__le__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is less than or equal to `other`.

`sl.__le__(other)` \<==\> `sl <= other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is less than or equal to `other` |

### `__ge__(other: object) -> NotImplementedType | bool`

Return `True` if and only if sorted list is greater than or equal to `other`.

`sl.__ge__(other)` \<==\> `sl >= other`

Comparisons use lexicographical order as with sequences.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `other` sequence | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if sorted list is greater than or equal to `other` |

### `__delitem__(index: int | slice) -> None`

Remove value at `index` from sorted list.

`sl.__delitem__(index)` \<==\> `del sl[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abcde")

del sl[2]
assert sl == ["a", "b", "d", "e"]

del sl[:2]
assert sl == ["d", "e"]
```

### `__len__() -> int`

Return the size of the sorted list.

`sl.__len__()` \<==\> `len(sl)`

Returns:

| Type | Description |
| --- | --- |
| `int` | size of sorted list |

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Lookup value at `index` in sorted list.

`sl.__getitem__(index)` \<==\> `sl[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | value or list of values |

Examples:

```
from pyochain.collections import SortedList
from pyochain import Vec

sl = SortedList("abcde")

assert sl[1] == "b"
assert sl[-1] == "e"
assert sl[2:5] == Vec("c", "d", "e")
```

### `__iadd__(other: Iterable[T]) -> Self`

In-place update of the sorted list with values from `other`.

`sl.__iadd__(other)` \<==\> `sl += other`

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(k*log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | other iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | existing sorted list |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("bat")
sl += "cat"
assert sl == SortedList(["a", "a", "b", "c", "t", "t"])
```

### `__imul__(num: int) -> Self`

In-place update of the sorted list with `num` shallow copies of values.

`sl.__imul__(num)` \<==\> `sl *= num`

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | count of shallow copies | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | existing sorted list |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abc")
sl *= 3
assert sl == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
```

### `__reversed__() -> PyoIterator[T]`

Return a reverse iterator over the sorted list.

`sl.__reversed__()` \<==\> `reversed(sl)`

Iterating the sorted list while adding or deleting values may raise a :exc:`RuntimeError` or fail to iterate over all values.

### `__setitem__(index: int | slice, value: T | Iterable[T]) -> None`

```
__setitem__(index: int, value: T) -> None
```

```
__setitem__(index: slice, value: Iterable[T]) -> Never
```

Delete the element at `index` and add *value* to the sorted list.

Unlike most `MutableSequence` implementations, there's no guarantee for `.[index] == value` after this operation.

> [!WARNING]
>
> Currently not implemented for slices.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |
| `value` | `T \| Iterable[T]` | value or iterable of values | *required* |

Examples:

```
from pyochain.collections import SortedList

sl = SortedList("abcde")

sl[2] = "f"
assert sl == SortedList(["a", "b", "d", "e", "f"])
```

### `append(value: T) -> None`

Add `value` to the `SortedList`.

Runtime complexity: `O(log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.append`, this method does not add the value to the end of the sorted list.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to add to the `SortedList` | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList()
sl.append(3)
sl.append(1)
sl.append(2)
assert sl == [1, 2, 3]

skl = SortedKeyList(neg)
skl.append(3)
skl.append(1)
skl.append(2)
assert skl == [3, 2, 1]
```

### `count(value: T) -> int`

Return number of occurrences of `value` in the sorted list.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to count in sorted list | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | count of occurrences of `value` in sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList
from operator import neg

sl = SortedList([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
assert sl.count(3) == 3

skl = SortedKeyList(neg, [4, 4, 4, 4, 3, 3, 3, 2, 2, 1])
assert skl.count(2) == 2
```

### `insert(index: int, value: T) -> None`

Add `value` to the `SortedList`. Prefer using `append` instead.

> [!WARNING]
>
> Unlike `list.insert`, this method does not add the value at the specified index, the latter is ignored.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | ignored, only here for compatibility with `MutableSequence` protocol. | *required* |
| `value` | `T` | value to insert | *required* |

### `pop(index: int = -1) -> T`

Remove and return value at `index` in sorted list.

Raise :exc:`IndexError` if the sorted list is empty or index is out of range.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | index of value (default -1) | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | value at `index` in sorted list |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList

sl = SortedList("abcde")
assert sl.pop() == "e"
assert sl.pop(2) == "c"
assert sl == SortedList(["a", "b", "d"])
```

### `extend(iterable: Iterable[T]) -> None`

Add all the values from *iterable* to the `BaseSortedList`.

Runtime complexity: `O(k*log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.extend`, this method does not add the values to the end of the sorted list.
>
> The values are added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | iterable of values to add | *required* |

Examples:

```
from pyochain.collections import SortedList, SortedKeyList

sl = SortedList()
sl.extend([3, 1, 2])
assert sl == SortedList([1, 2, 3])

from operator import neg

skl = SortedKeyList(neg)
skl.extend([3, 1, 2])
assert skl == [3, 2, 1]
```

### `reverse() -> None`

Warning: raise not-implemented error.

Sorted list maintains values in ascending sort order.

Values may not be reversed in-place.

Use `reversed(sl)` for an iterator over values in descending sort order.

Implemented to override `MutableSequence.reverse` which provides an erroneous default implementation.

## `SortedList`

Bases: `BaseSortedList[T]`

```

              flowchart TD
              pyochain.collections._sorted.SortedList[SortedList]
              pyochain.collections._sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoMutableSequence[PyoMutableSequence]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._list.BaseSortedList --> pyochain.collections._sorted.SortedList
                                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections._sorted._list.BaseSortedList
                                pyochain.abc._sequences.PyoSequence --> pyochain.abc._sequences.PyoMutableSequence
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                







              click pyochain.collections._sorted.SortedList href "" "pyochain.collections._sorted.SortedList"
              click pyochain.collections._sorted._list.BaseSortedList href "" "pyochain.collections._sorted._list.BaseSortedList"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoMutableSequence href "" "pyochain.abc._sequences.PyoMutableSequence"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted list is a sorted `MutableSequence`.

Sorted list values are maintained in sorted order and must be comparable.

The total ordering of values must not change while they are stored in the `SortedList`.

Sorted lists use lexicographical ordering semantics when compared to other sequences.

Some methods of `MutableSequence` are not supported and will raise not-implemented error.

Optional `iterable` argument provides an initial iterable of values to initialize the sorted list.

Runtime complexity: `O(n*log(n))`

```
from pyochain.collections import SortedList

sl = SortedList()
assert repr(sl) == "SortedList([])"
sl = SortedList([3, 1, 2, 5, 4])
assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
```

## `BaseSortedSet`

Bases: `PyoMutableSet[T]`, `PyoSequence[T]`, `BaseSortedListSet[T]`, `ABC`

```

              flowchart TD
              pyochain.collections._sorted.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._sorted.BaseSortedSet
                                pyochain.abc._set.PyoSet --> pyochain.abc._mutable_set.PyoMutableSet
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted.BaseSortedSet
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted.BaseSortedSet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                



              click pyochain.collections._sorted.BaseSortedSet href "" "pyochain.collections._sorted.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__contains__` | Return true if `value` is an element of the sorted set. |
| `__getitem__` | Lookup value at `index` in sorted set. |
| `__delitem__` | Remove value at `index` from sorted set. |
| `__len__` | Return the size of the sorted set. |
| `__iter__` | Return an iterator over the sorted set. |
| `__reversed__` | Return a reverse iterator over the sorted set. |
| `union` | Return new sorted set with values from itself and all `iterables`. |
| `add` | Add `value` to sorted set. |
| `clear` | Remove all values from sorted set. |
| `copy` | Return a shallow copy of the sorted set. |
| `count` | Return number of occurrences of `value` in the sorted set. |
| `discard` | Remove `value` from sorted set if it is a member. |
| `pop` | Remove and return value at `index` in sorted set. |
| `remove` | Remove `value` from sorted set; `value` must be a member. |
| `difference` | Return the difference of two or more sets as a new sorted set. |
| `difference_update` | Remove all values of `iterables` from this sorted set. |
| `intersection` | Return the intersection of two or more sets as a new sorted set. |
| `intersection_update` | In-place update of the sorted set with the intersection of `iterables`. |
| `symmetric_difference` | Return the symmetric difference with `other` as a new sorted set. |
| `symmetric_difference_update` | In-place update of the sorted set with the symmetric difference with `other`. |
| `update` | In-place update of the sorted set, adding values from all `iterables`. |

### `__contains__(value: object) -> bool`

Return true if `value` is an element of the sorted set.

`ss.__contains__(value)` \<==\> `value in ss`

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | search for value in sorted set | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` in sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert 3 in ss
assert not 6 in ss
```

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Lookup value at `index` in sorted set.

`ss.__getitem__(index)` \<==\> `ss[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | value or list of values |

Examples:

```
from pyochain.collections import SortedSet
from pyochain import Vec

ss = SortedSet("abcde")
assert ss[2] == "c"
assert ss[-1] == "e"
assert ss[2:5] == Vec("c", "d", "e")
```

### `__delitem__(index: int | slice) -> None`

Remove value at `index` from sorted set.

`ss.__delitem__(index)` \<==\> `del ss[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Examples:

```
from pyochain.collections import SortedSet
import pytest

ss = SortedSet("abcde")
del ss[2]
assert ss == SortedSet(["a", "b", "d", "e"])
del ss[:2]
assert ss == SortedSet(["d", "e"])
with pytest.raises(IndexError):
    del ss[10]
```

### `__len__() -> int`

Return the size of the sorted set.

`ss.__len__()` \<==\> `len(ss)`

Returns:

| Type | Description |
| --- | --- |
| `int` | size of sorted set |

### `__iter__() -> PyoIterator[T]`

Return an iterator over the sorted set.

`ss.__iter__()` \<==\> `iter(ss)`

Iterating the sorted set while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `__reversed__() -> PyoIterator[T]`

Return a reverse iterator over the sorted set.

`ss.__reversed__()` \<==\> `reversed(ss)`

Iterating the sorted set while adding or deleting values may raise a `RuntimeError` or fail to iterate over all values.

### `union(*iterables: Iterable[T]) -> Self`

Return new sorted set with values from itself and all `iterables`.

The `union` method also corresponds to operator `|`.

`ss.__or__(iterable)` \<==\> `ss | iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[T]` | iterable arguments | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.union([4, 5, 6, 7]) == SortedSet([1, 2, 3, 4, 5, 6, 7])
```

### `add(value: T) -> None`

Add `value` to sorted set.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to add to sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet()
ss.add(3)
ss.add(1)
ss.add(2)
assert ss == SortedSet([1, 2, 3])
```

### `clear() -> None`

Remove all values from sorted set.

Runtime complexity: `O(n)`

### `copy() -> Self`

Return a shallow copy of the sorted set.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

### `count(value: T) -> int`

Return number of occurrences of `value` in the sorted set.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | value to count in sorted set | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | number of occurrences of `value` in the sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.count(3) == 1
```

### `discard(value: T) -> None`

Remove `value` from sorted set if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to discard from sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.discard(5)
ss.discard(0)
assert ss == set([1, 2, 3, 4])
```

### `pop(index: int = -1) -> T`

Remove and return value at `index` in sorted set.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | index of value (default -1) | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | value at `index` |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet("abcde")
assert ss.pop() == "e"
assert ss.pop(2) == "c"
assert ss == SortedSet(["a", "b", "d"])
```

### `remove(value: T) -> None`

Remove `value` from sorted set; `value` must be a member.

If `value` is not a member, raise :exc:`KeyError`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | `value` to remove from sorted set | *required* |

Examples:

```
from pyochain.collections import SortedSet
import pytest

ss = SortedSet([1, 2, 3, 4, 5])
ss.remove(5)
assert ss == set([1, 2, 3, 4])
with pytest.raises(KeyError):
    ss.remove(0)
```

### `difference(*iterables: Iterable[Any]) -> Self`

Return the difference of two or more sets as a new sorted set.

The `difference` method also corresponds to operator `-`.

`ss.__sub__(iterable)` \<==\> `ss - iterable`

The difference is all values that are in this sorted set but not the other `iterables`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[Any]` | iterable arguments | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.difference([4, 5, 6, 7]) == SortedSet([1, 2, 3])
```

### `difference_update(*iterables: Iterable[T]) -> None`

Remove all values of `iterables` from this sorted set.

The `difference_update` method also corresponds to operator `-=`.

`ss.__isub__(iterable)` \<==\> `ss -= iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[T]` | iterable arguments | `()` |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.difference_update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3])
```

### `intersection(*iterables: Iterable[Any]) -> Self`

Return the intersection of two or more sets as a new sorted set.

The `intersection` method also corresponds to operator `&`.

`ss.__and__(iterable)` \<==\> `ss & iterable`

The intersection is all values that are in this sorted set and each of the other `iterables`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[Any]` | iterable arguments | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.intersection([4, 5, 6, 7]) == SortedSet([4, 5])
```

### `intersection_update(*iterables: Iterable[Any]) -> None`

In-place update of the sorted set with the intersection of `iterables`.

The `intersection_update` method also corresponds to operator `&=`.

`ss.__iand__(iterable)` \<==\> `ss &= iterable`

Keep only values found in itself and all `iterables`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[Any]` | iterable arguments | `()` |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.intersection_update([4, 5, 6, 7])
assert ss == SortedSet([4, 5])
```

### `symmetric_difference(other: Iterable[T]) -> Self`

Return the symmetric difference with `other` as a new sorted set.

The `symmetric_difference` method also corresponds to operator `^`.

`ss.__xor__(other)` \<==\> `ss ^ other`

The symmetric difference is all values tha are in exactly one of the sets.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | `other` iterable | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | new sorted set |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
assert ss.symmetric_difference([4, 5, 6, 7]) == SortedSet([1, 2, 3, 6, 7])
```

### `symmetric_difference_update(other: Iterable[T]) -> None`

In-place update of the sorted set with the symmetric difference with `other`.

The `symmetric_difference_update` method also corresponds to operator `^=`.

`ss.__ixor__(other)` \<==\> `ss ^= other`

Keep only values found in exactly one of itself and `other`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | `other` iterable | *required* |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.symmetric_difference_update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3, 6, 7])
```

### `update(*iterables: Iterable[T]) -> None`

In-place update of the sorted set, adding values from all `iterables`.

The `update` method also corresponds to operator `|=`.

`ss.__ior__(iterable)` \<==\> `ss |= iterable`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[T]` | iterable arguments | `()` |

Examples:

```
from pyochain.collections import SortedSet

ss = SortedSet([1, 2, 3, 4, 5])
ss.update([4, 5, 6, 7])
assert ss == SortedSet([1, 2, 3, 4, 5, 6, 7])
```

## `SortedSet`

Bases: `BaseSortedSet[T]`

```

              flowchart TD
              pyochain.collections._sorted.SortedSet[SortedSet]
              pyochain.collections._sorted._set.BaseSortedSet[BaseSortedSet]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.collections._sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections._sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections._sorted._set.BaseSortedSet --> pyochain.collections._sorted.SortedSet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.abc._set.PyoSet --> pyochain.abc._mutable_set.PyoMutableSet
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



                pyochain.collections._sorted._core.BaseSortedListSet --> pyochain.collections._sorted._set.BaseSortedSet
                                pyochain.collections._sorted._core.SortedCollection --> pyochain.collections._sorted._core.BaseSortedListSet
                




              click pyochain.collections._sorted.SortedSet href "" "pyochain.collections._sorted.SortedSet"
              click pyochain.collections._sorted._set.BaseSortedSet href "" "pyochain.collections._sorted._set.BaseSortedSet"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.collections._sorted._core.BaseSortedListSet href "" "pyochain.collections._sorted._core.BaseSortedListSet"
              click pyochain.collections._sorted._core.SortedCollection href "" "pyochain.collections._sorted._core.SortedCollection"
            
```

Sorted set is a `MutableSet` whose values are maintained in sorted order.

The design of sorted set is simple: sorted set uses a set for set-operations and maintains a sorted list of values.

Sorted set values must be hashable and comparable.

The hash and total ordering of values must not change while they are stored in the sorted set.

Sorted set comparisons use subset and superset relations.

Two sorted sets are equal if and only if every element of each sorted set is contained in the other (each is a subset of the other).

A sorted set is less than another sorted set if and only if the first sorted set is a proper subset of the second sorted set (is a subset, but is not equal).

A sorted set is greater than another sorted set if and only if the first sorted set is a proper superset of the second sorted set (is a superset, but is not equal).

Optional `iterable` argument provides an initial iterable of values to initialize the sorted set.

Runtime complexity: `O(n*log(n))`

```
from pyochain.collections import SortedSet

ss = SortedSet([3, 1, 2, 5, 4])
assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T] \| None` | initial values (optional) | `None` |

## `SortedItemsView`

Bases: `BaseSortedView[_K_co, _V_co]`, `PyoItemsView[_K_co, _V_co]`, `PyoSequence[tuple[_K_co, _V_co]]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections._sorted.SortedItemsView[SortedItemsView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoItemsView[PyoItemsView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted.SortedItemsView
                
                pyochain.abc._views.PyoItemsView --> pyochain.collections._sorted.SortedItemsView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoItemsView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc._views.PyoItemsView
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted.SortedItemsView
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                





              click pyochain.collections._sorted.SortedItemsView href "" "pyochain.collections._sorted.SortedItemsView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoItemsView href "" "pyochain.abc._views.PyoItemsView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted items view is a dynamic view of the sorted dict's items.

When the sorted dict's items change, the view reflects those changes.

The items view implements the set and sequence abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
>
> siv = SortedDict(a=1, b=2, c=3).items()
> assert siv[0] == ("a", 1)
> assert siv[-1] == ("c", 3)
> assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Lookup item at `index` in sorted items view. |

### `__getitem__(index: int | slice) -> tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]`

```
__getitem__(index: int) -> tuple[_K_co, _V_co]
```

```
__getitem__(index: slice) -> Vec[tuple[_K_co, _V_co]]
```

Lookup item at `index` in sorted items view.

`siv.__getitem__(index)` \<==\> `siv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `tuple[_K_co, _V_co] \| Vec[tuple[_K_co, _V_co]]` | item or list of items |

Examples:

```
from pyochain import Vec
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=1, b=2, c=3)
siv = sd.items()
assert siv[0] == ("a", 1)
assert siv[-1] == ("c", 3)
assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
with pytest.raises(IndexError):
    siv[100]
```

## `SortedKeysView`

Bases: `BaseSortedView[_K_co, Any]`, `PyoKeysView[_K_co]`, `PyoSequence[_K_co]`, `Generic[_K_co]`

```

              flowchart TD
              pyochain.collections._sorted.SortedKeysView[SortedKeysView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoKeysView[PyoKeysView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted.SortedKeysView
                
                pyochain.abc._views.PyoKeysView --> pyochain.collections._sorted.SortedKeysView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoKeysView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc._views.PyoKeysView
                                pyochain.abc._collection.PyoCollection --> pyochain.abc._set.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted.SortedKeysView
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                





              click pyochain.collections._sorted.SortedKeysView href "" "pyochain.collections._sorted.SortedKeysView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoKeysView href "" "pyochain.abc._views.PyoKeysView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted keys view is a dynamic view of the sorted dict's keys.

When the sorted dict's keys change, the view reflects those changes.

The keys view implements the set and sequence abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Set, Seq
> from pyochain.collections import SortedDict
>
> data = Seq("a", "b", "c")
>
> skv = (
>     data
>     .iter()
>     .enumerate()
>     .map_star(lambda i, x: (x, i))
>     .collect(SortedDict)
>     .keys()
> )
> assert skv == Set(data)
> assert skv[0] == "a"
> assert skv[-1] == "c"
> assert skv[:] == Vec(data)
> assert repr(skv) == "SortedKeysView(SortedDict({'a': 0, 'b': 1, 'c': 2}))"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Lookup key at `index` in sorted keys views. |

### `__getitem__(index: int | slice) -> _K_co | Vec[_K_co]`

```
__getitem__(index: int) -> _K_co
```

```
__getitem__(index: slice) -> Vec[_K_co]
```

Lookup key at `index` in sorted keys views.

`skv.__getitem__(index)` \<==\> `skv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_K_co \| Vec[_K_co]` | key or list of keys |

Examples:

```
from pyochain import Ok, Err, Vec
from pyochain.collections import SortedDict
import pytest

skv = SortedDict(a=1, b=2, c=3).keys()
assert skv[0] == "a"
assert skv[-1] == "c"
assert skv[:] == Vec("a", "b", "c")
with pytest.raises(IndexError):
    skv[100]
```

## `SortedValuesView`

Bases: `BaseSortedView[Any, _V_co]`, `PyoValuesView[_V_co]`, `PyoSequence[_V_co]`, `Generic[_V_co]`

```

              flowchart TD
              pyochain.collections._sorted.SortedValuesView[SortedValuesView]
              pyochain.collections._sorted._views.BaseSortedView[BaseSortedView]
              pyochain.abc._views.PyoValuesView[PyoValuesView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._sequences.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections._sorted._views.BaseSortedView --> pyochain.collections._sorted.SortedValuesView
                
                pyochain.abc._views.PyoValuesView --> pyochain.collections._sorted.SortedValuesView
                                pyochain.abc._views.PyoMappingView --> pyochain.abc._views.PyoValuesView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._collection.PyoCollection --> pyochain.abc._views.PyoValuesView
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



                pyochain.abc._sequences.PyoSequence --> pyochain.collections._sorted.SortedValuesView
                                pyochain.abc._sequences.PyoReversible --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc._sequences.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                





              click pyochain.collections._sorted.SortedValuesView href "" "pyochain.collections._sorted.SortedValuesView"
              click pyochain.collections._sorted._views.BaseSortedView href "" "pyochain.collections._sorted._views.BaseSortedView"
              click pyochain.abc._views.PyoValuesView href "" "pyochain.abc._views.PyoValuesView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._sequences.PyoSequence href "" "pyochain.abc._sequences.PyoSequence"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Sorted values view is a dynamic view of the sorted dict's values.

When the sorted dict's values change, the view reflects those changes.

The values view implements the sequence abstract base class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
> from pyochain.collections import SortedDict
>
> svv = SortedDict(a=2, b=1, c=3).values()
> assert svv[0] == 2
> assert svv[-1] == 3
> assert svv[:] == Vec(2, 1, 3)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Lookup value at `index` in sorted values view. |

### `__getitem__(index: int | slice) -> _V_co | Vec[_V_co]`

```
__getitem__(index: int) -> _V_co
```

```
__getitem__(index: slice) -> Vec[_V_co]
```

Lookup value at `index` in sorted values view.

`siv.__getitem__(index)` \<==\> `siv[index]`

Supports slicing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | integer or slice for indexing | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_V_co \| Vec[_V_co]` | value or list of values |

Examples:

```
from pyochain import Vec
from pyochain.collections import SortedDict
import pytest

sd = SortedDict(a=2, b=1, c=3)
svv = sd.values()
assert svv[0] == 2
assert svv[-1] == 3
assert svv[:] == Vec(2, 1, 3)
with pytest.raises(IndexError):
    svv[100]
```
