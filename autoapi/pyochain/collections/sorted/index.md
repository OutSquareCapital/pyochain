# `pyochain.collections.sorted`

This module provides collections types that maintain their elements in sorted order.

Adapted from python-sortedcontainers (https://github.com/grantjenks/python-sortedcontainers).

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedListSet` |  |
| `BaseSortedDict` |  |
| `SortedDict` | A `MutableMapping` whose keys are maintained in sorted order. |
| `SortedKeyDict` | A `MutableMapping` whose keys are maintained in sorted order based on a key function. |
| `SortedKeyList` | A `MutableSequence` that maintains its values in sorted order based on a key function. |
| `SortedKeySet` | A `MutableSet` whose values are maintained in sorted order based on a key function. |
| `BaseSortedList` |  |
| `SortedList` | A `MutableSequence` that maintains its values in sorted order. |
| `BaseSortedSet` |  |
| `SortedSet` | A `MutableSet` whose values are maintained in sorted order. |
| `SortedItemsView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s items. |
| `SortedKeysView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s keys. |
| `SortedValuesView` | A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s values, ordered by their keys. |

## `BaseSortedListSet[T]`

Bases: `SortedCollection[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted.BaseSortedListSet
                


              click pyochain.collections.sorted.BaseSortedListSet href "" "pyochain.collections.sorted.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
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
| `value` | `T` | Value to discard from the `SortedCollection`. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> data = Range(1, 6)
>
> sl = SortedList(data)
> sl.discard(5)
> sl.discard(0)
> assert sl == [1, 2, 3, 4]
>
> skl = SortedKeyList(neg, data.rev())
> skl.discard(1)
> skl.discard(0)
> assert skl == [5, 4, 3, 2]
> ```

### `remove(value: T) -> None`

Remove `value` from the `SortedCollection`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to remove from the `SortedCollection`. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `ValueError` | If `value` is not a member of a [`BaseSortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList> "            BaseSortedList[T]"). |
| `KeyError` | If `value` is not a member of a [`BaseSortedSet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_set/index.md#pyochain.collections.sorted._set.BaseSortedSet> "            BaseSortedSet[T]"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
> import pytest
>
> data = range(1, 6)
>
> sl = SortedList(data)
> sl.remove(5)
> assert sl == [1, 2, 3, 4]
> with pytest.raises(ValueError, match="0 not in list"):
>     sl.remove(0)
>
> skl = SortedKeyList(neg, data)
> skl.remove(5)
> assert skl == [4, 3, 2, 1]
> with pytest.raises(ValueError, match="0 not in list"):
>     skl.remove(0)
> ```

### `copy() -> Self`

Return a shallow copy of the `SortedCollection`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedCollection` with the same values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([3, 1, 2])
> copied = sl.copy()
> copied.append(4)
> assert sl == [1, 2, 3]
> assert copied == [1, 2, 3, 4]
> ```

## `BaseSortedDict[K: SupportsHashableAndRichComparison, V]`

Bases: `PyoMutableMapping[K, V]`, `SortedCollection[K]`, `PyoReversible[K]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections.sorted.BaseSortedDict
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
                




                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections.sorted.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.collections.sorted.BaseSortedDict href "" "pyochain.collections.sorted.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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
| `__delitem__` | Remove the item identified by `key` from the `BaseSortedDict`. |
| `__iter__` | Return an `Iterator` over the keys of the `BaseSortedDict`. |
| `__reversed__` | Return a reverse `Iterator` over the keys of the `BaseSortedDict`. |
| `__setitem__` | Store `value` under `key` in the `BaseSortedDict`. |
| `copy` | Return a shallow copy of the `BaseSortedDict`. |
| `clear` | Remove all items from the `BaseSortedDict`. |
| `keys` | Return a dynamic view of the `BaseSortedDict`'s keys. |
| `items` | Return a dynamic view of the `BaseSortedDict`'s items. |
| `values` | Return a dynamic view of the `BaseSortedDict`'s values. |
| `pop` | Remove the item identified by `key` and return its value. |
| `popitem` | Remove and return the `(key, value)` pair at `index` in the `BaseSortedDict`. |
| `peekitem` | Return the `(key, value)` pair at `index` in the `BaseSortedDict`. |
| `setdefault` | Return the value of the item identified by `key`, inserting `default` if `key` is missing. |
| `update` | Update the `BaseSortedDict` in place with items from `m` and `kwargs`. |

### `__delitem__(key: K) -> None`

Remove the item identified by `key` from the `BaseSortedDict`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | Key of the item. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If `key` is not in the `BaseSortedDict`. |

> [!NOTE]
>
> **Example**
>
> ```
> import pytest
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict(a=1, b=2, c=3)
> del sd["b"]
> assert sd == SortedDict(a=1, c=3)
> with pytest.raises(KeyError):
>     del sd["z"]
> ```

### `__iter__() -> PyoIterator[K]`

Return an `Iterator` over the keys of the `BaseSortedDict`.

Adding or deleting items while iterating may skip or repeat keys.

### `__reversed__() -> PyoIterator[K]`

Return a reverse `Iterator` over the keys of the `BaseSortedDict`.

Adding or deleting items while iterating may skip or repeat keys.

### `__setitem__(key: K, value: V) -> None`

Store `value` under `key` in the `BaseSortedDict`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | Key of the item. | *required* |
| `value` | `V` | Value of the item. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict()
> sd["c"] = 3
> sd["a"] = 1
> sd["b"] = 2
> assert sd == SortedDict(a=1, b=2, c=3)
> ```

### `copy() -> Self`

Return a shallow copy of the `BaseSortedDict`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedDict` with the same items. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict(b=2, a=1)
> copied = sd.copy()
> copied["c"] = 3
> assert sd == SortedDict(a=1, b=2)
> assert copied == SortedDict(a=1, b=2, c=3)
> ```

### `clear() -> None`

Remove all items from the `BaseSortedDict`.

Runtime complexity: `O(n)`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict(a=1, b=2)
> sd.clear()
> assert sd.len() == 0
> ```

### `keys() -> SortedKeysView[K]`

Return a dynamic view of the `BaseSortedDict`'s keys.

See [`SortedKeysView`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/index.md#pyochain.collections.sorted.SortedKeysView> "            SortedKeysView") for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedKeysView[K]` | A new `SortedKeysView`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> assert SortedDict(b=2, a=1).keys()[0] == "a"
> ```

### `items() -> SortedItemsView[K, V]`

Return a dynamic view of the `BaseSortedDict`'s items.

See [`SortedItemsView`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/index.md#pyochain.collections.sorted.SortedItemsView> "            SortedItemsView") for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedItemsView[K, V]` | A new `SortedItemsView`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> assert SortedDict(b=2, a=1).items()[0] == ("a", 1)
> ```

### `values() -> SortedValuesView[V]`

Return a dynamic view of the `BaseSortedDict`'s values.

The values are ordered by their keys.

See [`SortedValuesView`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/index.md#pyochain.collections.sorted.SortedValuesView> "            SortedValuesView") for details.

Returns:

| Type | Description |
| --- | --- |
| `SortedValuesView[V]` | A new `SortedValuesView`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> assert SortedDict(b=1, a=2).values()[0] == 2
> ```

### `pop[T=Never](key: K, default: T = ...) -> V | T`

```
pop(key: K) -> V
```

```
pop(key: K, default: V) -> V
```

```
pop[T](key: K, default: T) -> V | T
```

Remove the item identified by `key` and return its value.

If `key` is not found, return `default` if given.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | Key of the item. | *required* |
| `default` | `T` | Value to return if `key` is not found. | `...` |

Returns:

| Type | Description |
| --- | --- |
| `V \| T` | Value of the item, or `default`. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If `key` is not found and `default` is not given. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> assert sd.pop("c") == 3
> assert sd.pop("z", 26) == 26
> with pytest.raises(KeyError):
>     sd.pop("y")
> ```

### `popitem(index: int = -1) -> tuple[K, V]`

Remove and return the `(key, value)` pair at `index` in the `BaseSortedDict`.

`index` defaults to -1, the last item in the `BaseSortedDict`. Specify `index=0` for the first item.

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Index of the item. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `tuple[K, V]` | Key and value pair. |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If the `BaseSortedDict` is empty. |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> assert sd.popitem() == ("c", 3)
> assert sd.popitem(0) == ("a", 1)
> with pytest.raises(IndexError):
>     sd.popitem(100)
> ```

### `peekitem(index: int = -1) -> tuple[K, V]`

Return the `(key, value)` pair at `index` in the `BaseSortedDict`.

`index` defaults to -1, the last item in the `BaseSortedDict`.

Specify `index=0` for the first item.

Unlike [`popitem`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.BaseSortedDict.popitem> "            popitem(index: int = -1) -> tuple[K, V]"), the `BaseSortedDict` is not modified.

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Index of the item. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `tuple[K, V]` | Key and value pair. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If the `BaseSortedDict` is empty or `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> assert sd.peekitem() == ("c", 3)
> assert sd.peekitem(0) == ("a", 1)
> with pytest.raises(IndexError):
>     sd.peekitem(100)
> ```

### `setdefault[T](key: K, default: V | T | None = None) -> V | T | None`

```
setdefault[T](key: K, default: None = None) -> T | None
```

```
setdefault(key: K, default: V) -> V
```

Return the value of the item identified by `key`, inserting `default` if `key` is missing.

If `key` is in the `BaseSortedDict`, return its value.

Otherwise, insert `key` with value `default` and return `default`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | Key of the item. | *required* |
| `default` | `V \| T \| None` | Value to insert if `key` is missing. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `V \| T \| None` | Value of the item identified by `key`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict()
> assert sd.setdefault("a", 1) == 1
> assert sd.setdefault("a", 10) == 1
> assert sd == SortedDict(a=1)
> ```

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

Update the `BaseSortedDict` in place with items from `m` and `kwargs`.

Overwrites existing items.

`m` may be:

- a `Mapping`
- an `Iterable` of `(key, value)` pairs

Keyword arguments are added as items with `str` keys.

See [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]") for details.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `m` | `SupportsKeysAndGetItem[K, V] \| Iterable[tuple[K, V]]` | `Mapping` or `Iterable` of `(key, value)` pairs. | `()` |
| `**kwargs` | `V` | Items with `str` keys. | `{}` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> sd = SortedDict(a=1)
> sd.update({"c": 3}, b=2)
> sd.update([("a", 0)])
> assert sd == SortedDict(a=0, b=2, c=3)
> ```

## `SortedDict[K: SupportsHashableAndRichComparison, V]`

Bases: `BaseSortedDict[K, V]`

```

              flowchart TD
              pyochain.collections.sorted.SortedDict[SortedDict]
              pyochain.collections.sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections.sorted._dict.BaseSortedDict --> pyochain.collections.sorted.SortedDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections.sorted._dict.BaseSortedDict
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
                




                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections.sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                






              click pyochain.collections.sorted.SortedDict href "" "pyochain.collections.sorted.SortedDict"
              click pyochain.collections.sorted._dict.BaseSortedDict href "" "pyochain.collections.sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A `MutableMapping` whose keys are maintained in sorted order.

A `SortedDict` uses an internal `dict` to store items and maintains a [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.SortedList> "            SortedList[T: SupportsRichComparison]") of keys.

Keys must be hashable and comparable.

The hash and total ordering of keys must not change while they are stored in the `SortedDict`.

A `SortedDict` may only be compared for equality and inequality, with any other `Mapping`.

Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedDict`.

If a key is seen more than once, the last value associated with it is stored.

Keyword arguments are added as items with `str` keys.

If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> d = {"a": 1, "b": 2}
>
> assert SortedDict([("a", 1), ("b", 2)]) == d
> assert SortedDict({"a": 1, "b": 2}) == d
> assert SortedDict(a=1, b=2) == d
> assert SortedDict([("a", 0), ("a", 1)], b=2) == d
> assert SortedDict(a=1) != d
> with pytest.raises(TypeError):
>     SortedDict(a=1) < SortedDict(a=1, b=2)
> ```

## `SortedKeyDict[K: SupportsHashableAndRichComparison, V, OT: SupportsHashableAndRichComparison]`

Bases: `BaseSortedDict[K, V]`, `KeyedCollection[K, OT]`

```

              flowchart TD
              pyochain.collections.sorted.SortedKeyDict[SortedKeyDict]
              pyochain.collections.sorted._dict.BaseSortedDict[BaseSortedDict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.collections.sorted._dict.BaseSortedDict --> pyochain.collections.sorted.SortedKeyDict
                                pyochain.abc._mappings.PyoMutableMapping --> pyochain.collections.sorted._dict.BaseSortedDict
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
                




                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._dict.BaseSortedDict
                
                pyochain.abc._sequences.PyoReversible --> pyochain.collections.sorted._dict.BaseSortedDict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted.SortedKeyDict
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted.SortedKeyDict href "" "pyochain.collections.sorted.SortedKeyDict"
              click pyochain.collections.sorted._dict.BaseSortedDict href "" "pyochain.collections.sorted._dict.BaseSortedDict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A `MutableMapping` whose keys are maintained in sorted order based on a key function.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each dictionary key.

It must be passed positionally, before all other arguments.

Keys must be hashable, and the results of the key function must be comparable.

Optional `iterable` argument provides an initial `Mapping`, or `Iterable` of `(key, value)` pairs, to initialize the `SortedKeyDict`.

If a key is seen more than once, the last value associated with it is stored.

Keyword arguments are added as items with `str` keys. If a key is given both in `iterable` and as a keyword argument, the keyword argument's value is stored.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeyDict
> from operator import neg
>
> skd = SortedKeyDict(neg, [(1, "a"), (2, "b")])
> assert skd == {1: "a", 2: "b"}
> assert repr(skd) == "SortedKeyDict(<built-in function neg>, {2: 'b', 1: 'a'})"
> assert skd.peekitem(0) == (2, "b")
> ```

## `SortedKeyList[T, OT: SupportsRichComparison]`

Bases: `BaseSortedList[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.sorted.SortedKeyList[SortedKeyList]
              pyochain.collections.sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._list.BaseSortedList --> pyochain.collections.sorted.SortedKeyList
                                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._list.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted._list.BaseSortedList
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
                





                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted.SortedKeyList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted.SortedKeyList href "" "pyochain.collections.sorted.SortedKeyList"
              click pyochain.collections.sorted._list.BaseSortedList href "" "pyochain.collections.sorted._list.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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

A `MutableSequence` that maintains its values in sorted order based on a key function.

Values are ordered by the result of the key function applied to each of them.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeyList`.

Runtime complexity: `O(n*log(n))`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeyList
> from operator import neg
>
> skl = SortedKeyList(neg)
> assert repr(skl) == "SortedKeyList(<built-in function neg>, [])"
> skl = SortedKeyList(neg, [3, 1, 2])
> assert repr(skl) == "SortedKeyList(<built-in function neg>, [3, 2, 1])"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SortedKeyList`. |

### `__new__(key: KeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new `SortedKeyList`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `KeyFunc[T, OT]` | Function used to extract the comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedKeyList`. |

## `SortedKeySet[T, OT: SupportsHashableAndRichComparison]`

Bases: `BaseSortedSet[T]`, `KeyedCollection[T, OT]`

```

              flowchart TD
              pyochain.collections.sorted.SortedKeySet[SortedKeySet]
              pyochain.collections.sorted._set.BaseSortedSet[BaseSortedSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.KeyedCollection[KeyedCollection]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._set.BaseSortedSet --> pyochain.collections.sorted.SortedKeySet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted._set.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._set.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                


                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted.SortedKeySet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted.SortedKeySet href "" "pyochain.collections.sorted.SortedKeySet"
              click pyochain.collections.sorted._set.BaseSortedSet href "" "pyochain.collections.sorted._set.BaseSortedSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.KeyedCollection href "" "pyochain.collections.sorted._core.KeyedCollection"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

A `MutableSet` whose values are maintained in sorted order based on a key function.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SortedKeySet`, whose values are ordered by a key function. |

### `__new__(key: SetKeyFunc[T, OT], iterable: Iterable[T] | None = None) -> Self`

Create a new `SortedKeySet`, whose values are ordered by a key function.

The `key` argument defines a `Callable` that, like the `key` argument to Python's `sorted` function, extracts a comparison key from each value.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedKeySet`.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `SetKeyFunc[T, OT]` | Function used to extract the comparison key. | *required* |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SortedKeySet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedKeySet
> from operator import neg
>
> ss = SortedKeySet(neg, [3, 1, 2, 5, 4])
> assert repr(ss) == "SortedKeySet(<built-in function neg>, [5, 4, 3, 2, 1])"
> ```

## `BaseSortedList[T]`

Bases: `BaseSortedListSet[T]`, `PyoMutableSequence[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted.BaseSortedList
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
                






              click pyochain.collections.sorted.BaseSortedList href "" "pyochain.collections.sorted.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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
| `__add__` | Return a new `BaseSortedList` containing the values of both `self` and `other`. |
| `__mul__` | Return a new `BaseSortedList` with `num` shallow copies of each value. |
| `__iter__` | Return an `Iterator` over the `BaseSortedList`. |
| `__contains__` | Return `True` if `value` is an element of the `BaseSortedList`. |
| `__eq__` | Return `True` if and only if the `BaseSortedList` is equal to `other`. |
| `__ne__` | Return `True` if and only if the `BaseSortedList` is not equal to `other`. |
| `__lt__` | Return `True` if and only if the `BaseSortedList` is less than `other`. |
| `__gt__` | Return `True` if and only if the `BaseSortedList` is greater than `other`. |
| `__le__` | Return `True` if and only if the `BaseSortedList` is less than or equal to `other`. |
| `__ge__` | Return `True` if and only if the `BaseSortedList` is greater than or equal to `other`. |
| `__delitem__` | Remove the value at `index` from the `BaseSortedList`. |
| `__len__` | Return the size of the `BaseSortedList`. |
| `__getitem__` | Return the value at `index` in the `BaseSortedList`. |
| `__iadd__` | Add the values from `other` to the `BaseSortedList`, in place. |
| `__imul__` | Replace the values of the `BaseSortedList` with `num` shallow copies of each value, in place. |
| `__reversed__` | Return a reverse `Iterator` over the `BaseSortedList`. |
| `__setitem__` | Delete the value at `index` and add `value` to the `BaseSortedList`. |
| `append` | Add `value` to the `BaseSortedList`. |
| `count` | Return the number of occurrences of `value` in the `BaseSortedList`. |
| `insert` | Add `value` to the `BaseSortedList`. Prefer [`append`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList.append> "            append(value: T) -> None") instead. |
| `pop` | Remove and return the value at `index` in the `BaseSortedList`. |
| `extend` | Add all the values from `iterable` to the `BaseSortedList`. |
| `reverse` | Not supported: a `BaseSortedList` maintains its values in sorted order, they may not be reversed in place. |

### `__add__(other: Iterable[T]) -> Self`

Return a new `BaseSortedList` containing the values of both `self` and `other`.

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl1 = SortedList("bat")
> sl2 = SortedList("cat")
> added = sl1 + sl2
> assert added == SortedList(["a", "a", "b", "c", "t", "t"])
>
> skl1 = SortedKeyList(neg, [5, 4, 3])
> skl2 = SortedKeyList(neg, [2, 1, 0])
> new = skl1 + skl2
> assert new == [5, 4, 3, 2, 1, 0]
> ```

### `__mul__(num: int) -> Self`

Return a new `BaseSortedList` with `num` shallow copies of each value.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | Count of shallow copies. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList("abc")
> new = sl * 3
> assert new == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
>
> skl = SortedKeyList(neg, [3, 2, 1])
> new = skl * 2
> assert new == [3, 3, 2, 2, 1, 1]
> ```

### `__iter__() -> PyoIterator[T]`

Return an `Iterator` over the `BaseSortedList`.

Adding or deleting values while iterating may skip or repeat values.

### `__contains__(value: object) -> bool`

Return `True` if `value` is an element of the `BaseSortedList`.

Runtime complexity: `O(log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | Value to search for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` is in the `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([1, 2, 3, 4, 5])
> assert 3 in sl
>
> skl = SortedKeyList(neg, [1, 2, 3, 4, 5])
> assert 3 in skl
> ```

### `__eq__(other: object) -> bool`

Return `True` if and only if the `BaseSortedList` is equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

If `other` is not a `Sequence`, return `NotImplemented`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the `BaseSortedList` is equal to `other`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedSet
>
> sl = SortedList([3, 1, 2])
> assert sl == [1, 2, 3]
> assert sl == (1, 2, 3)
> assert sl == range(1, 4)
> assert sl == Vec(1, 2, 3)
> assert sl == SortedList([1, 2, 3])
> assert sl == SortedSet([1, 2, 3])
> assert not sl == {1, 2, 3}
> ```

### `__ne__(other: object) -> bool`

Return `True` if and only if the `BaseSortedList` is not equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

If `other` is not a `Sequence`, return `NotImplemented`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the `BaseSortedList` is not equal to `other`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([3, 1, 2])
> assert sl != [1, 2]
> assert sl != (1, 2, 4)
> assert sl != {1, 2, 3}
> ```

### `__lt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is less than `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is less than `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeySet
> import pytest
>
> sl = SortedList([1, 2, 3])
> assert sl < [1, 2, 4]
> assert sl < (1, 2, 3, 0)
> assert sl < SortedKeySet(abs, [1, 2, 4])
> assert not sl < [1, 2, 3]
> with pytest.raises(TypeError):
>     sl < {1, 2, 3}
> ```

### `__gt__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is greater than `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is greater than `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl > [1, 2, 2, 9]
> assert sl > (1, 2)
> assert not sl > [1, 2, 3]
> ```

### `__le__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is less than or equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is less than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl <= [1, 2, 3]
> assert sl <= (1, 3)
> assert not sl <= [1, 2]
> ```

### `__ge__(other: object) -> NotImplementedType | bool`

Return `True` if and only if the `BaseSortedList` is greater than or equal to `other`.

Comparisons use lexicographical order, as with any `Sequence`.

Runtime complexity: `O(n)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | `Sequence` to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `NotImplementedType \| bool` | `True` if the `BaseSortedList` is greater than or equal to `other`, `NotImplemented` if `other` is not a `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> assert sl >= [1, 2, 3]
> assert sl >= (1, 2)
> assert not sl >= [1, 3]
> ```

### `__delitem__(index: int | slice) -> None`

Remove the value at `index` from the `BaseSortedList`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> del sl[2]
> assert sl == ["a", "b", "d", "e"]
>
> del sl[:2]
> assert sl == ["d", "e"]
> ```

### `__len__() -> int`

Return the size of the `BaseSortedList`.

Returns:

| Type | Description |
| --- | --- |
| `int` | Size of the `BaseSortedList`. |

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Return the value at `index` in the `BaseSortedList`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> assert sl[1] == "b"
> assert sl[-1] == "e"
> assert sl[2:5] == Vec("c", "d", "e")
> ```

### `__iadd__(other: Iterable[T]) -> Self`

Add the values from `other` to the `BaseSortedList`, in place.

Values in `other` do not need to be in sorted order.

Runtime complexity: `O(k*log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The same `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("bat")
> sl += "cat"
> assert sl == SortedList(["a", "a", "b", "c", "t", "t"])
> ```

### `__imul__(num: int) -> Self`

Replace the values of the `BaseSortedList` with `num` shallow copies of each value, in place.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `num` | `int` | Count of shallow copies. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The same `BaseSortedList`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abc")
> sl *= 3
> assert sl == SortedList(["a", "a", "a", "b", "b", "b", "c", "c", "c"])
> ```

### `__reversed__() -> PyoIterator[T]`

Return a reverse `Iterator` over the `BaseSortedList`.

Adding or deleting values while iterating may skip or repeat values.

### `__setitem__(index: int | slice, value: T | Iterable[T]) -> None`

```
__setitem__(index: int, value: T) -> None
```

```
__setitem__(index: slice, value: Iterable[T]) -> Never
```

Delete the value at `index` and add `value` to the `BaseSortedList`.

Unlike most `MutableSequence` implementations, there's no guarantee that `sl[index] == value` after this operation.

> [!WARNING]
>
> `slice` assignment is not supported and raises a `TypeError`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | Index of the value to replace. | *required* |
| `value` | `T \| Iterable[T]` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
>
> sl[2] = "f"
> assert sl == SortedList(["a", "b", "d", "e", "f"])
> ```

### `append(value: T) -> None`

Add `value` to the `BaseSortedList`.

Runtime complexity: `O(log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.append`, this method does not add the value to the end of the `BaseSortedList`.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList()
> sl.append(3)
> sl.append(1)
> sl.append(2)
> assert sl == [1, 2, 3]
>
> skl = SortedKeyList(neg)
> skl.append(3)
> skl.append(1)
> skl.append(2)
> assert skl == [3, 2, 1]
> ```

### `count(value: T) -> int`

Return the number of occurrences of `value` in the `BaseSortedList`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to count. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Number of occurrences of `value`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])
> assert sl.count(3) == 3
>
> skl = SortedKeyList(neg, [4, 4, 4, 4, 3, 3, 3, 2, 2, 1])
> assert skl.count(2) == 2
> ```

### `insert(index: int, value: T) -> None`

Add `value` to the `BaseSortedList`. Prefer [`append`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.BaseSortedList.append> "            append(value: T) -> None") instead.

> [!WARNING]
>
> Unlike `list.insert`, this method does not add the value at the specified index, the latter is ignored.
>
> The value is added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Ignored, only here for compatibility with the `MutableSequence` protocol. | *required* |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList([1, 2, 3])
> sl.insert(0, 4)
> assert sl == [1, 2, 3, 4]
> ```

### `pop(index: int = -1) -> T`

Remove and return the value at `index` in the `BaseSortedList`.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Index of the value. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | Value at `index`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If the `BaseSortedList` is empty or `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList("abcde")
> assert sl.pop() == "e"
> assert sl.pop(2) == "c"
> assert sl == SortedList(["a", "b", "d"])
> ```

### `extend(iterable: Iterable[T]) -> None`

Add all the values from `iterable` to the `BaseSortedList`.

Runtime complexity: `O(k*log(n))` -- approximate.

> [!WARNING]
>
> Unlike `list.extend`, this method does not add the values to the end of the `BaseSortedList`.
>
> The values are added in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | Values to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList, SortedKeyList
> from operator import neg
>
> sl = SortedList()
> sl.extend([3, 1, 2])
> assert sl == SortedList([1, 2, 3])
>
> skl = SortedKeyList(neg)
> skl.extend([3, 1, 2])
> assert skl == [3, 2, 1]
> ```

### `reverse() -> None`

Not supported: a `BaseSortedList` maintains its values in sorted order, they may not be reversed in place.

Use `sl.rev()` or `reversed(sl)` for an `Iterator` over values in descending order.

Implemented to override `MutableSequence.reverse`, which provides an erroneous default implementation.

Raises:

| Type | Description |
| --- | --- |
| `NotImplementedError` | Always. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
> import pytest
>
> sl = SortedList([1, 2, 3])
> with pytest.raises(NotImplementedError):
>     sl.reverse()
> assert sl.rev().collect(Seq) == (3, 2, 1)
> ```

## `SortedList[T: SupportsRichComparison]`

Bases: `BaseSortedList[T]`

```

              flowchart TD
              pyochain.collections.sorted.SortedList[SortedList]
              pyochain.collections.sorted._list.BaseSortedList[BaseSortedList]
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]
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

                              pyochain.collections.sorted._list.BaseSortedList --> pyochain.collections.sorted.SortedList
                                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._list.BaseSortedList
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                

                pyochain.abc._sequences.PyoMutableSequence --> pyochain.collections.sorted._list.BaseSortedList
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
                







              click pyochain.collections.sorted.SortedList href "" "pyochain.collections.sorted.SortedList"
              click pyochain.collections.sorted._list.BaseSortedList href "" "pyochain.collections.sorted._list.BaseSortedList"
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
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

A `MutableSequence` that maintains its values in sorted order.

Values must be comparable.

The total ordering of values must not change while they are stored in the `SortedList`.

A `SortedList` uses lexicographical ordering semantics when compared to any other `Sequence`.

Some methods of `MutableSequence` are not supported: `reverse` and `slice` assignment.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedList`.

Runtime complexity: `O(n*log(n))`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedList
>
> sl = SortedList()
> assert repr(sl) == "SortedList([])"
> sl = SortedList([3, 1, 2, 5, 4])
> assert repr(sl) == "SortedList([1, 2, 3, 4, 5])"
> ```

## `BaseSortedSet[T]`

Bases: `PyoMutableSet[T]`, `PyoSequence[T]`, `BaseSortedListSet[T]`, `ABC`

```

              flowchart TD
              pyochain.collections.sorted.BaseSortedSet[BaseSortedSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                



              click pyochain.collections.sorted.BaseSortedSet href "" "pyochain.collections.sorted.BaseSortedSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

Methods:

| Name | Description |
| --- | --- |
| `__contains__` | Return `True` if `value` is an element of the `BaseSortedSet`. |
| `__getitem__` | Return the value at `index` in the `BaseSortedSet`. |
| `__delitem__` | Remove the value at `index` from the `BaseSortedSet`. |
| `__len__` | Return the size of the `BaseSortedSet`. |
| `__iter__` | Return an `Iterator` over the `BaseSortedSet`. |
| `__reversed__` | Return a reverse `Iterator` over the `BaseSortedSet`. |
| `union` | Return a new `BaseSortedSet` with the values of both `self` and `iterable`. |
| `add` | Add `value` to the `BaseSortedSet`. |
| `clear` | Remove all values from the `BaseSortedSet`. |
| `copy` | Return a shallow copy of the `BaseSortedSet`. |
| `count` | Return the number of occurrences of `value` in the `BaseSortedSet`. |
| `discard` | Remove `value` from the `BaseSortedSet` if it is a member. |
| `pop` | Remove and return the value at `index` in the `BaseSortedSet`. |
| `remove` | Remove `value` from the `BaseSortedSet`. |
| `difference` | Return the values that are in the `BaseSortedSet` but not in `other`, as a new `BaseSortedSet`. |
| `difference_update` | Remove all values of `other` from the `BaseSortedSet`, in place. |
| `intersection` | Return the values that are both in the `BaseSortedSet` and in `other`, as a new `BaseSortedSet`. |
| `intersection_update` | Keep only the values that are also in `other`, in place. |
| `symmetric_difference` | Return the values that are in exactly one of the `BaseSortedSet` and `other`, as a new `BaseSortedSet`. |
| `symmetric_difference_update` | Keep only the values that are in exactly one of the `BaseSortedSet` and `other`, in place. |
| `update` | Add the values from `iterable` to the `BaseSortedSet`, in place. |

### `__contains__(value: object) -> bool`

Return `True` if `value` is an element of the `BaseSortedSet`.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | Value to search for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `value` is in the `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert 3 in ss
> assert not 6 in ss
> ```

### `__getitem__(index: int | slice) -> T | Vec[T]`

```
__getitem__(index: int) -> T
```

```
__getitem__(index: slice) -> Vec[T]
```

Return the value at `index` in the `BaseSortedSet`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| Vec[T]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet("abcde")
> assert ss[2] == "c"
> assert ss[-1] == "e"
> assert ss[2:5] == Vec("c", "d", "e")
> ```

### `__delitem__(index: int | slice) -> None`

Remove the value at `index` from the `BaseSortedSet`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
> import pytest
>
> ss = SortedSet("abcde")
> del ss[2]
> assert ss == SortedSet(["a", "b", "d", "e"])
> del ss[:2]
> assert ss == SortedSet(["d", "e"])
> with pytest.raises(IndexError):
>     del ss[10]
> ```

### `__len__() -> int`

Return the size of the `BaseSortedSet`.

Returns:

| Type | Description |
| --- | --- |
| `int` | Size of the `BaseSortedSet`. |

### `__iter__() -> PyoIterator[T]`

Return an `Iterator` over the `BaseSortedSet`.

Adding or deleting values from the `BaseSortedSet` while iterating may skip or repeat values.

### `__reversed__() -> PyoIterator[T]`

Return a reverse `Iterator` over the `BaseSortedSet`.

Adding or deleting values while iterating the `BaseSortedSet` may skip or repeat values.

### `union[O: SupportsHashableAndRichComparison](other: Iterable[O]) -> BaseSortedSet[T | O]`

Return a new `BaseSortedSet` with the values of both `self` and `iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[O]` | Values to add. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.union([4, 5, 6, 7]) == SortedSet([1, 2, 3, 4, 5, 6, 7])
> ```

### `add(value: T) -> None`

Add `value` to the `BaseSortedSet`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet()
> ss.add(3)
> ss.add(1)
> ss.add(2)
> ss.add(2)
> assert ss == SortedSet([1, 2, 3])
> ```

### `clear() -> None`

Remove all values from the `BaseSortedSet`.

Runtime complexity: `O(n)`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3])
> ss.clear()
> assert ss.is_empty()
> ```

### `copy() -> Self`

Return a shallow copy of the `BaseSortedSet`.

Runtime complexity: `O(n)`

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet` with the same values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([3, 1, 2])
> copied = ss.copy()
> copied.add(4)
> assert ss == SortedSet([1, 2, 3])
> assert copied == SortedSet([1, 2, 3, 4])
> ```

### `count(value: T) -> int`

Return the number of occurrences of `value` in the `BaseSortedSet`.

Since by definition, a `BaseSortedSet` contains no duplicate values, this method returns either 0 or 1.

Runtime complexity: `O(1)`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to count. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | Number of occurrences of `value`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.count(3) == 1
> assert ss.count(6) == 0
> ```

### `discard(value: T) -> None`

Remove `value` from the `BaseSortedSet` if it is a member.

If `value` is not a member, do nothing.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to discard. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.discard(5)
> ss.discard(0)
> assert ss == set([1, 2, 3, 4])
> ```

### `pop(index: int = -1) -> T`

Remove and return the value at `index` in the `BaseSortedSet`.

Negative indices are supported.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Index of the value. | `-1` |

Returns:

| Type | Description |
| --- | --- |
| `T` | Value at `index`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If the `BaseSortedSet` is empty or `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet("abcde")
> assert ss.pop() == "e"
> assert ss.pop(2) == "c"
> assert ss == SortedSet(["a", "b", "d"])
> ```

### `remove(value: T) -> None`

Remove `value` from the `BaseSortedSet`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | Value to remove. | *required* |

Raises:

| Type | Description |
| --- | --- |
| `KeyError` | If `value` is not a member. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
> import pytest
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.remove(5)
> assert ss == set([1, 2, 3, 4])
> with pytest.raises(KeyError):
>     ss.remove(0)
> ```

### `difference(other: Iterable[Any]) -> Self`

Return the values that are in the `BaseSortedSet` but not in `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to remove. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.difference([4, 5, 6, 7]) == SortedSet([1, 2, 3])
> ```

### `difference_update(other: Iterable[T]) -> None`

Remove all values of `other` from the `BaseSortedSet`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.difference_update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3])
> ```

### `intersection(other: Iterable[Any]) -> Self`

Return the values that are both in the `BaseSortedSet` and in `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to intersect with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.intersection([4, 5, 6, 7]) == SortedSet([4, 5])
> ```

### `intersection_update(other: Iterable[Any]) -> None`

Keep only the values that are also in `other`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | Values to intersect with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.intersection_update([4, 5, 6, 7])
> assert ss == SortedSet([4, 5])
> ```

### `symmetric_difference[O: SupportsHashableAndRichComparison](other: Iterable[O]) -> BaseSortedSet[T | O]`

Return the values that are in exactly one of the `BaseSortedSet` and `other`, as a new `BaseSortedSet`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[O]` | Values to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `BaseSortedSet[T \| O]` | A new `BaseSortedSet`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> assert ss.symmetric_difference([4, 5, 6, 7]) == SortedSet([1, 2, 3, 6, 7])
> ```

### `symmetric_difference_update(other: Iterable[T]) -> None`

Keep only the values that are in exactly one of the `BaseSortedSet` and `other`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[T]` | Values to compare with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.symmetric_difference_update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3, 6, 7])
> ```

### `update(iterable: Iterable[T]) -> None`

Add the values from `iterable` to the `BaseSortedSet`, in place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T]` | Values to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([1, 2, 3, 4, 5])
> ss.update([4, 5, 6, 7])
> assert ss == SortedSet([1, 2, 3, 4, 5, 6, 7])
> ```

## `SortedSet[T: SupportsHashableAndRichComparison]`

Bases: `BaseSortedSet[T]`

```

              flowchart TD
              pyochain.collections.sorted.SortedSet[SortedSet]
              pyochain.collections.sorted._set.BaseSortedSet[BaseSortedSet]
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
              pyochain.collections.sorted._core.BaseSortedListSet[BaseSortedListSet]
              pyochain.collections.sorted._core.SortedCollection[SortedCollection]

                              pyochain.collections.sorted._set.BaseSortedSet --> pyochain.collections.sorted.SortedSet
                                pyochain.abc._mutable_set.PyoMutableSet --> pyochain.collections.sorted._set.BaseSortedSet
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted._set.BaseSortedSet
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
                



                pyochain.collections.sorted._core.BaseSortedListSet --> pyochain.collections.sorted._set.BaseSortedSet
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.BaseSortedListSet
                




              click pyochain.collections.sorted.SortedSet href "" "pyochain.collections.sorted.SortedSet"
              click pyochain.collections.sorted._set.BaseSortedSet href "" "pyochain.collections.sorted._set.BaseSortedSet"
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
              click pyochain.collections.sorted._core.BaseSortedListSet href "" "pyochain.collections.sorted._core.BaseSortedListSet"
              click pyochain.collections.sorted._core.SortedCollection href "" "pyochain.collections.sorted._core.SortedCollection"
            
```

A `MutableSet` whose values are maintained in sorted order.

A `SortedSet` uses a `set` for membership tests and set operations, and maintains an internal [`SortedList`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_list/index.md#pyochain.collections.sorted._list.SortedList> "            SortedList[T: SupportsRichComparison]") of values.

Values must be hashable and comparable.

The hash and total ordering of values must not change while they are stored in the `SortedSet`.

A `SortedSet` can be compared with a `set`, a `frozenset` or another `SortedSet`, using subset and superset relations:

- They are equal if and only if each is a subset of the other.
- The `SortedSet` is less than `other` if and only if it is a proper subset of it.
- The `SortedSet` is greater than `other` if and only if it is a proper superset of it.

Comparing with any other type returns `NotImplemented`.

Optional `iterable` argument provides an initial `Iterable` of values to initialize the `SortedSet`.

Runtime complexity: `O(n*log(n))`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `Iterable[T] \| None` | Initial values. | `None` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedSet
>
> ss = SortedSet([3, 1, 2, 5, 4])
> assert repr(ss) == "SortedSet([1, 2, 3, 4, 5])"
> assert SortedSet([1, 2]) < SortedSet([1, 2, 3])
> assert SortedSet([1, 2]) == {1, 2}
> assert SortedSet([1, 2]) >= frozenset({1})
> assert SortedSet([1, 2]) != [1, 2]
> ```

## `SortedItemsView`

Bases: `BaseSortedView[_K_co, _V_co]`, `PyoItemsView[_K_co, _V_co]`, `PyoSequence[tuple[_K_co, _V_co]]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.collections.sorted.SortedItemsView[SortedItemsView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted.SortedItemsView
                
                pyochain.abc._views.PyoItemsView --> pyochain.collections.sorted.SortedItemsView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted.SortedItemsView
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
                





              click pyochain.collections.sorted.SortedItemsView href "" "pyochain.collections.sorted.SortedItemsView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s items.

When the `SortedDict`'s items change, the `SortedItemsView` reflects those changes.

The `SortedItemsView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> siv = SortedDict(a=1, b=2, c=3).items()
> assert siv[0] == ("a", 1)
> assert siv[-1] == ("c", 3)
> assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Return the item at `index` in the `SortedItemsView`. |

### `__getitem__(index: int | slice) -> tuple[_K_co, _V_co] | Vec[tuple[_K_co, _V_co]]`

```
__getitem__(index: int) -> tuple[_K_co, _V_co]
```

```
__getitem__(index: slice) -> Vec[tuple[_K_co, _V_co]]
```

Return the item at `index` in the `SortedItemsView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `tuple[_K_co, _V_co] \| Vec[tuple[_K_co, _V_co]]` | The item, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of items for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=1, b=2, c=3)
> siv = sd.items()
> assert siv[0] == ("a", 1)
> assert siv[-1] == ("c", 3)
> assert siv[:] == Vec(("a", 1), ("b", 2), ("c", 3))
> with pytest.raises(IndexError):
>     siv[100]
> ```

## `SortedKeysView`

Bases: `BaseSortedView[_K_co, Any]`, `PyoKeysView[_K_co]`, `PyoSequence[_K_co]`, `Generic[_K_co]`

```

              flowchart TD
              pyochain.collections.sorted.SortedKeysView[SortedKeysView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted.SortedKeysView
                
                pyochain.abc._views.PyoKeysView --> pyochain.collections.sorted.SortedKeysView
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
                




                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted.SortedKeysView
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
                





              click pyochain.collections.sorted.SortedKeysView href "" "pyochain.collections.sorted.SortedKeysView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s keys.

When the `SortedDict`'s keys change, the `SortedKeysView` reflects those changes.

The `SortedKeysView` implements the `Set` and `Sequence` abstract base classes.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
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
| `__getitem__` | Return the key at `index` in the `SortedKeysView`. |

### `__getitem__(index: int | slice) -> _K_co | Vec[_K_co]`

```
__getitem__(index: int) -> _K_co
```

```
__getitem__(index: slice) -> Vec[_K_co]
```

Return the key at `index` in the `SortedKeysView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_K_co \| Vec[_K_co]` | The key, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of keys for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> skv = SortedDict(a=1, b=2, c=3).keys()
> assert skv[0] == "a"
> assert skv[-1] == "c"
> assert skv[:] == Vec("a", "b", "c")
> with pytest.raises(IndexError):
>     skv[100]
> ```

## `SortedValuesView`

Bases: `BaseSortedView[Any, _V_co]`, `PyoValuesView[_V_co]`, `PyoSequence[_V_co]`, `Generic[_V_co]`

```

              flowchart TD
              pyochain.collections.sorted.SortedValuesView[SortedValuesView]
              pyochain.collections.sorted._views.BaseSortedView[BaseSortedView]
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

                              pyochain.collections.sorted._views.BaseSortedView --> pyochain.collections.sorted.SortedValuesView
                
                pyochain.abc._views.PyoValuesView --> pyochain.collections.sorted.SortedValuesView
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
                



                pyochain.abc._sequences.PyoSequence --> pyochain.collections.sorted.SortedValuesView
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
                





              click pyochain.collections.sorted.SortedValuesView href "" "pyochain.collections.sorted.SortedValuesView"
              click pyochain.collections.sorted._views.BaseSortedView href "" "pyochain.collections.sorted._views.BaseSortedView"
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

A dynamic view of a [`SortedDict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/sorted/_dict/index.md#pyochain.collections.sorted._dict.SortedDict> "            SortedDict[K: SupportsHashableAndRichComparison, V]")'s values, ordered by their keys.

When the `SortedDict`'s values change, the `SortedValuesView` reflects those changes.

The `SortedValuesView` implements the `Sequence` abstract base class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
>
> svv = SortedDict(a=2, b=1, c=3).values()
> assert svv[0] == 2
> assert svv[-1] == 3
> assert svv[:] == Vec(2, 1, 3)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__getitem__` | Return the value at `index` in the `SortedValuesView`. |

### `__getitem__(index: int | slice) -> _V_co | Vec[_V_co]`

```
__getitem__(index: int) -> _V_co
```

```
__getitem__(index: slice) -> Vec[_V_co]
```

Return the value at `index` in the `SortedValuesView`.

Supports `slice`.

Runtime complexity: `O(log(n))` -- approximate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice` | `int` or `slice` for indexing. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `_V_co \| Vec[_V_co]` | The value, or a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Vec> "            Vec[T]") of values for a `slice`. |

Raises:

| Type | Description |
| --- | --- |
| `IndexError` | If `index` is out of range. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.collections.sorted import SortedDict
> import pytest
>
> sd = SortedDict(a=2, b=1, c=3)
> svv = sd.values()
> assert svv[0] == 2
> assert svv[-1] == 3
> assert svv[:] == Vec(2, 1, 3)
> with pytest.raises(IndexError):
>     svv[100]
> ```
