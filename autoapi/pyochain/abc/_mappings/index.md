# `pyochain.abc._mappings`

Classes:

| Name | Description |
| --- | --- |
| `PyoMapping` | Extends [`PyoCollection[K]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Mapping[K, V]`. |
| `PyoMutableMapping` | Extends [`PyoMapping[K, V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping> "            PyoMapping") and `collections.abc.MutableMapping[K, V]`. |

## `PyoMapping`

Bases: `PyoCollection[_K]`, `Mapping[_K, _V_co]`, `Generic[_K, _V_co]`

```

              flowchart TD
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                




              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoCollection[K]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Mapping[K, V]`.

Serves as a base class for pyochain mappings, such as [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict").

Any concrete subclass must implement the required `Mapping` dunder methods:

- `__getitem__`
- `__iter__`
- `__len__`

Methods:

| Name | Description |
| --- | --- |
| `keys` | Return a view of the `Mapping` keys. |
| `values` | Return a view of the `Mapping` values. |
| `items` | Return a view of the `Mapping` items. |
| `get_item` | Retrieve a value from the `MutableMapping`. |

### `keys() -> PyoKeysView[_K]`

Return a view of the `Mapping` keys.

Returns:

| Type | Description |
| --- | --- |
| `PyoKeysView[_K]` | A view of the dictionary's keys. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
> from pyochain.abc import PyoKeysView
>
> data = Dict(a=1, b=2)
> keys = data.keys()
> assert isinstance(keys, PyoKeysView)
> assert keys.pipe(tuple) == ("a", "b")
> assert repr(keys) == "PyoKeysView(Dict('a': 1, 'b': 2))"
> ```

### `values() -> PyoValuesView[_V_co]`

Return a view of the `Mapping` values.

Returns:

| Type | Description |
| --- | --- |
| `PyoValuesView[_V_co]` | A view of the dictionary's values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
> from pyochain.abc import PyoValuesView
>
> data = Dict(a=1, b=2)
> values = data.values()
> assert isinstance(values, PyoValuesView)
> assert values.pipe(tuple) == (1, 2)
> assert repr(values) == "PyoValuesView(Dict('a': 1, 'b': 2))"
> ```

### `items() -> PyoItemsView[_K, _V_co]`

Return a view of the `Mapping` items.

Returns:

| Type | Description |
| --- | --- |
| `PyoItemsView[_K, _V_co]` | A view of the dictionary's (key, value) pairs. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
> from pyochain.abc import PyoItemsView
>
> data = Dict(a=1, b=2)
> items = data.items()
> assert isinstance(items, PyoItemsView)
> assert items.pipe(tuple) == (("a", 1), ("b", 2))
> assert repr(items) == "PyoItemsView(Dict('a': 1, 'b': 2))"
> ```

### `get_item(key: _K) -> Option[_V_co]`

Retrieve a value from the `MutableMapping`.

Returns `Some(value)` if the **key** exists, or [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Null> "            Null") if it does not.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `_K` | The key to look up. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[_V_co]` | `Some(value)` that is associated with the **key**, or `Null` if not found. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Some
>
> data = Dict(a=1)
> item = data.get_item("a")
> assert item == Some(1)
> assert data.get_item("x").unwrap_or("Not Found") == "Not Found"
> ```

## `PyoMutableMapping`

Bases: `PyoMapping[K, V]`, `MutableMapping[K, V]`

```

              flowchart TD
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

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
                





              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoMapping[K, V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping> "            PyoMapping") and `collections.abc.MutableMapping[K, V]`.

Serves as a base class for pyochain mutable mappings, such as [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict").

Any concrete subclass must implement the required `MutableMapping` dunder methods:

- `__getitem__`
- `__setitem__`
- `__delitem__`
- `__iter__`
- `__len__`

Methods:

| Name | Description |
| --- | --- |
| `popitem` | Remove and return a (key, value) pair from the `PyoMutableMapping`. |
| `update` | In-place update of *self*, with key-value pairs from another `Mapping` or `Iterable`. |
| `insert` | Insert a key-value pair into the `MutableMapping`. |
| `try_insert` | Tries to insert a key-value pair into the `MutableMapping`, and returns a [`Result[V, KeyError]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") containing the value in the entry (if successful). |
| `remove` | Remove a **key** from the `MutableMapping` and return its value if it existed. |
| `remove_entry` | Remove a key from the `MutableMapping` and return the item if it existed. |

### `popitem() -> tuple[K, V]`

Remove and return a (key, value) pair from the `PyoMutableMapping`.

Pairs are returned in LIFO order in the default implementation.

It can be useful to destructively iterate over *self*, as often used in set algorithms.

Raises `KeyError` if the `PyoMutableMapping` is empty.

Returns:

| Type | Description |
| --- | --- |
| `tuple[K, V]` | The removed (key, value) pair. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Ok, Err
>
> d = Dict(a=1, b=2)
> popped = d.popitem()
> assert popped == ("b", 2)
> popped = d.popitem()
> assert popped == ("a", 1)
> try:
>     res = Ok(d.popitem())
> except KeyError as e:
>     res = Err(e)
> assert repr(res) == '''Err(KeyError('popitem(): dictionary is empty'))'''
> # LIFO order is preserved
> d = Dict(a=1, b=2, c=3)
> assert d.popitem() == ("c", 3)
> assert d.popitem() == ("b", 2)
> assert d.popitem() == ("a", 1)
> assert d.is_empty()
> ```

### `update(m: object = ..., /, **kwargs: V) -> None`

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

In-place update of *self*, with key-value pairs from another `Mapping` or `Iterable`.

Keywords will be applied after the *m* argument, allowing for additional updates.

If a key already exists in *self*, its value will be overwritten.

If a given key is present in both *m* and *kwargs*, the value from the latter will be the one effectively present in the resulting [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `m` | `object` | The `Mapping` or `Iterable` to update *self* from. | `...` |
| `**kwargs` | `V` | Additional key-value pairs to update *self* with. | `{}` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> d = Dict({1: "a", 2: "b"})
> d.update({2: "c", 3: "d"})
> assert d == Dict({1: "a", 2: "c", 3: "d"})
> d.update([(3, "e"), (4, "f")])
> assert d == Dict({1: "a", 2: "c", 3: "e", 4: "f"})
> d1 = Dict({"John": 30, "Jane": 25})
> d1.update({"John": 26, "Doe": 22}, John=31, Mary=28)
> assert d1 == Dict({"John": 31, "Jane": 25, "Doe": 22, "Mary": 28})
> ```

### `insert(key: K, value: V) -> Option[V]`

Insert a key-value pair into the `MutableMapping`.

If the `MutableMapping` did not have this **key** present, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") is returned.

If the `MutableMapping` did have this **key** present, the **value** is updated, and the old value is returned.

The **key** is not updated.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | The key to insert. | *required* |
| `value` | `V` | The value associated with the key. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[V]` | The previous value associated with the key, or None if the key was not present. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Some
>
> data = Dict(())
> assert data.insert(37, "a").is_none()
> assert not data.is_empty()
>
> assert data.insert(37, "b") == Some("a")
> assert data.insert(37, "c") == Some("b")
> assert data[37] == "c"
> ```

### `try_insert(key: K, value: V) -> Result[V, KeyError]`

Tries to insert a key-value pair into the `MutableMapping`, and returns a [`Result[V, KeyError]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") containing the value in the entry (if successful).

If the `MutableMapping` already had this **key** present, nothing is updated, and an error containing the occupied entry and the value is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | The key to insert. | *required* |
| `value` | `V` | The value associated with the key. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[V, KeyError]` | [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Ok> "            Ok") containing the value if the **key** was not present, or [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Err> "            Err") containing a `KeyError` if the **key** already existed. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Err
>
> d = Dict(())
> assert d.try_insert("a", 1).unwrap() == 1
>
> x = d.try_insert("a", 2)
> assert x.is_err()
> unwrapped = x.unwrap_err()
> assert isinstance(unwrapped, KeyError)
> assert repr(unwrapped) == "KeyError('Key a already exists with value 1.')"
>
> assert d == Dict(a=1)
> ```

### `remove(key: K) -> Option[V]`

Remove a **key** from the `MutableMapping` and return its value if it existed.

Equivalent to `dict.pop(key, None)`, with an [`Option`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") return type.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | The key to remove. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[V]` | The value associated with the removed **key**, or `None` if the **key** was not present. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Some
>
> data = Dict(a=1, b=2)
> assert data.remove("a") == Some(1)
> assert data.remove("c").is_none()
> ```

### `remove_entry(key: K) -> Option[tuple[K, V]]`

Remove a key from the `MutableMapping` and return the item if it existed.

Return an [`Option[tuple[K, V]]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") containing the (key, value) pair if the key was present.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `K` | The key to remove. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[tuple[K, V]]` | `Some((key, value))` pair associated with the removed key, or `None` if the **key** was not present. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Some
>
> data = Dict(a=1, b=2)
> assert data.remove_entry("a") == Some(("a", 1))
> assert data.remove_entry("c").is_none()
> ```
