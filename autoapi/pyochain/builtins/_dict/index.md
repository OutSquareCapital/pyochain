# `pyochain.builtins._dict`

Classes:

| Name | Description |
| --- | --- |
| `Dict` | A `Dict` is a key-value store similar to Python's built-in `dict`, but with additional methods inspired by Rust's `HashMap`. |

## `Dict[K, V]`

Bases: `PyoMutableMapping[K, V]`, `PyoReversible[K]`, `KwargsWrapper[object, dict[str, object], Dict[str, object]]`

```

              flowchart TD
              pyochain.builtins._dict.Dict[Dict]
              pyochain.abc._mappings.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.KwargsWrapper[KwargsWrapper]
              pyochain.constructors.FromKwargs[FromKwargs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.builtins._dict.Dict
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
                




                pyochain.abc._sequences.PyoReversible --> pyochain.builtins._dict.Dict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.constructors.KwargsWrapper --> pyochain.builtins._dict.Dict
                                pyochain.constructors.FromKwargs --> pyochain.constructors.KwargsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromKwargs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.KwargsWrapper
                



              click pyochain.builtins._dict.Dict href "" "pyochain.builtins._dict.Dict"
              click pyochain.abc._mappings.PyoMutableMapping href "" "pyochain.abc._mappings.PyoMutableMapping"
              click pyochain.abc._mappings.PyoMapping href "" "pyochain.abc._mappings.PyoMapping"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._sequences.PyoReversible href "" "pyochain.abc._sequences.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.KwargsWrapper href "" "pyochain.constructors.KwargsWrapper"
              click pyochain.constructors.FromKwargs href "" "pyochain.constructors.FromKwargs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

A `Dict` is a key-value store similar to Python's built-in `dict`, but with additional methods inspired by Rust's `HashMap`.

Implement the `MutableMapping` interface, so all standard dictionary operations are supported.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Dict` instance. |
| `from_keys` | Create a `Dict` from an iterable of keys, all mapped to the same value. |
| `from_object` | Create a `Dict` from an object `__dict__` attribute. |
| `copy` | Create a shallow copy of the `Dict`. |
| `union` | Merge another `dict` or `Dict` with this `Dict`, returning a new one with the combined key-value pairs. |
| `union_mut` | Merge another `dict` or `Dict` into `Self` in-place. |

### `__new__(iterable: DictConvertible[K, V] = (), /, **kwargs: V) -> Dict[K, V]`

```
__new__(iterable: DictConvertible[K, V]) -> Dict[K, V]
```

```
__new__() -> Dict[K, V]
```

```
__new__(**kwargs: V) -> Dict[str, V]
```

```
__new__[K1, V1](
    iterable: DictConvertible[str, V], /, **kwargs: V
) -> Dict[str, V]
```

Create a new `Dict` instance.

Accept the same input types as the built-in `dict`, including `Mapping`, `Iterable` of key-value pairs, and objects implementing `__getitem__()` and `keys()`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `iterable` | `DictConvertible[K, V]` | Initial data for the Dict that can converted to a dictionary. | `()` |
| `**kwargs` | `V` | Additional key-value pairs to include in the Dict. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[K, V]` | A new `Dict` instance containing the provided key-value pairs. |

**See Also**

- [`wrap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/constructors/index.md#pyochain.constructors.Wrapper.wrap> "            wrap(wrapped: In) -> Out           abstractmethod       staticmethod   "): Create a `Dict` from an existing dictionary, no-copy.
- [`of`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/constructors/index.md#pyochain.constructors.FromKwargs.of> "            of(**elements: In) -> Out           abstractmethod       staticmethod   "): Create a `Dict` from keyword arguments.
- [`Dict::from_object`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_dict/index.md#pyochain.builtins._dict.Dict.from_object> "            from_object(obj: object) -> Dict[str, object]           staticmethod   "): Create a `Dict` from an object's `__dict__` attribute, no-copy.

> [!NOTE]
>
> **Example**
>
> The most straightforward way to create a `Dict` is from a standard Python `dict`.
>
> This will copy the data, just like the built-in `dict` constructor.
>
> ```
> py_dict = {1: "a", 2: "b"}
> pyochain_dict = Dict(py_dict)
> assert pyochain_dict == Dict({1: "a", 2: "b"})
> ```
>
> Another common case is when you have an iterable of key-value pairs, such as the one returned by `dict::items`, or an `Iterator` of tuples.
>
> ```
> names = Seq("alice", "bob", "charlie", "dave")
> ages = (30, 25, 35, 40)
> records = names.iter().zip(ages).collect(Dict)
> assert records == Dict({"alice": 30, "bob": 25, "charlie": 35, "dave": 40})
> assert records.items().iter().collect(Seq) == (
>     ("alice", 30),
>     ("bob", 25),
>     ("charlie", 35),
>     ("dave", 40),
> )
> ```
>
> Any object that implements the `Mapping` protocol can also be directly converted to a `Dict`:
>
> ```
> from collections.abc import Mapping, Iterator, Iterable
> from dataclasses import dataclass
>
> @dataclass
> class CustomMapping(Mapping[int, str]):
>     data: dict[int, str]
>
>     def __getitem__(self, key: int) -> str:
>         return self.data[key]
>
>     def __iter__(self) -> Iterator[int]:
>         return iter(self.data)
>
>     def __len__(self) -> int:
>         return len(self.data)
>
> custom_mapping = CustomMapping({1: "a", 2: "b"})
> assert Dict(custom_mapping) == Dict({1: "a", 2: "b"})
> ```
>
> But it can also be as minimal as an object that implements `__getitem__` and `keys`:
>
> ```
> class MinimalDictLike:
>     def __init__(self, data: dict[int, str]) -> None:
>         self._data = data
>
>     def keys(self) -> Iterable[int]:
>         return iter(self._data)
>
>     def __getitem__(self, key: int) -> str:
>         return self._data[key]
>
> minimal_dict_like = MinimalDictLike({1: "a", 2: "b"})
> assert Dict(minimal_dict_like) == Dict({1: "a", 2: "b"})
> ```

### `from_keys[K1, V1](keys: Iterable[K1], value: V1 | None = None) -> Dict[K1, V1]`

```
from_keys[K1](
    keys: Iterable[K1], value: None = None
) -> Dict[K1, None]
```

```
from_keys[K1, V1](
    keys: Iterable[K1], value: V1
) -> Dict[K1, V1]
```

Create a `Dict` from an iterable of keys, all mapped to the same value.

This is the equivalent of `dict.fromkeys`, but returns a `Dict` instance.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `keys` | `Iterable[K1]` | An iterable of keys to include in the mapping. | *required* |
| `value` | `V1 \| None` | The value that each key will be mapped to. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[K1, V1]` | A new `Dict` instance containing the specified keys and value. |

> [!NOTE]
>
> **Example**
>
> ```
> d = Dict.from_keys(["a", "b", "c"], 1)
> assert d == Dict(a=1, b=1, c=1)
> d2 = Dict.from_keys("abc")
> assert d2 == Dict(a=None, b=None, c=None)
> ```

### `from_object(obj: object) -> Dict[str, object]`

Create a `Dict` from an object `__dict__` attribute.

We can't know in advance the values types, so we use `object`.

Syntactic sugar for `Dict.from_ref(obj.__dict__)`.

> [!WARNING]
>
> This take a direct reference to the object's `__dict__`, so any modifications to the resulting `Dict` will also affect the original object's attributes, and vice versa.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `obj` | `object` | The object whose `__dict__` attribute will be used to create the `Dict`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Dict[str, object]` | A new `Dict` instance containing the attributes of the object. |

> [!NOTE]
>
> **Example**
>
> ```
> from dataclasses import dataclass
>
> @dataclass
> class Person:
>     name: str
>     age: int
>
> person = Person("Alice", 30)
> pyo_dict = Dict.from_object(person)
> assert pyo_dict == Dict(name="Alice", age=30)
> assert pyo_dict.insert("name", "Bob") == Some("Alice")
> assert person == Person(name="Bob", age=30)
> ```

### `copy() -> Dict[K, V]`

Create a shallow copy of the `Dict`.

Returns:

| Type | Description |
| --- | --- |
| `Dict[K, V]` | The copied `Dict` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> d1 = Dict(a=1, b=2)
> d2 = d1.copy()
> assert d2 == Dict(a=1, b=2)
> assert d1 is not d2
> ```

### `union[T1, T2](other: IntoDict[T1, T2]) -> Dict[K | T1, V | T2]`

Merge another `dict` or `Dict` with this `Dict`, returning a new one with the combined key-value pairs.

If there are duplicate keys, the values from *other* will overwrite those in `Self`.

This is equivalent to `|` on a standard Python `dict`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoDict[T1, T2]` | The other mapping to merge with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Dict[K \| T1, V \| T2]` | A new mapping containing the merged key-value pairs. |

**See Also**

- [`Dict::union_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_dict/index.md#pyochain.builtins._dict.Dict.union_mut> "            union_mut(other: SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]]) -> Self"): Merge another mapping into `Self` in-place.

> [!NOTE]
>
> **Example**
>
> ```
> d1 = Dict(a=1, b=2)
> d2 = Dict(c=2, d=3)
> d3 = d1.union(d2)
> assert d3 == Dict(a=1, b=2, c=2, d=3)
> assert d1 is not d3 and d2 is not d3
> ```

### `union_mut(other: SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]]) -> Self`

Merge another `dict` or `Dict` into `Self` in-place.

If there are duplicate keys, the values from *other* will overwrite those in `Self`.

This is equivalent to `|=` on a standard Python `dict`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `SupportsKeysAndGetItem[K, V] \| Iterable[tuple[K, V]]` | The other mapping to merge with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Dict` instance after merging. |

**See Also**

- [`Dict::union`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_dict/index.md#pyochain.builtins._dict.Dict.union> "            union[T1, T2](other: IntoDict[T1, T2]) -> Dict[K | T1, V | T2]"): Merge another mapping with `Self` in a new `Dict`.
- [`Dict::update`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMutableMapping.update> "            update(m: object = ..., /, **kwargs: V) -> None") to accept any compatible `Iterable`.

> [!NOTE]
>
> **Example**
>
> ```
> d1 = Dict(a=1, b=2)
> d2 = Dict(c=2, d=3)
> d1.union_mut(d2)
> assert d1 == Dict(a=1, b=2, c=2, d=3)
> d1.union_mut((("e", 4), ("f", 5)))
> assert d1 == Dict(a=1, b=2, c=2, d=3, e=4, f=5)
> assert d1.insert("b", 100) == Some(2)
> assert d1 == Dict(a=1, b=100, c=2, d=3, e=4, f=5)
> assert d2 == Dict(c=2, d=3)
> ```
