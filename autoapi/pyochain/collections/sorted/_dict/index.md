# `pyochain.collections.sorted._dict`

Classes:

| Name | Description |
| --- | --- |
| `BaseSortedDict` |  |
| `SortedDict` | A `MutableMapping` whose keys are maintained in sorted order. |
| `SortedKeyDict` | A `MutableMapping` whose keys are maintained in sorted order based on a key function. |

## `BaseSortedDict[K: SupportsHashableAndRichComparison, V]`

Bases: `PyoMutableMapping[K, V]`, `SortedCollection[K]`, `PyoReversible[K]`, `ABC`

```

              flowchart TD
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
              pyochain.collections.sorted._dict.SortedDict[SortedDict]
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

                              pyochain.collections.sorted._dict.BaseSortedDict --> pyochain.collections.sorted._dict.SortedDict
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
                






              click pyochain.collections.sorted._dict.SortedDict href "" "pyochain.collections.sorted._dict.SortedDict"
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
              pyochain.collections.sorted._dict.SortedKeyDict[SortedKeyDict]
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

                              pyochain.collections.sorted._dict.BaseSortedDict --> pyochain.collections.sorted._dict.SortedKeyDict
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
                




                pyochain.collections.sorted._core.KeyedCollection --> pyochain.collections.sorted._dict.SortedKeyDict
                                pyochain.collections.sorted._core.SortedCollection --> pyochain.collections.sorted._core.KeyedCollection
                



              click pyochain.collections.sorted._dict.SortedKeyDict href "" "pyochain.collections.sorted._dict.SortedKeyDict"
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
