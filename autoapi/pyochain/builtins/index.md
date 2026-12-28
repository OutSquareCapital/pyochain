# `pyochain.builtins`

Classes:

| Name | Description |
| --- | --- |
| `Dict` | A `Dict` is a key-value store similar to Python's built-in `dict`, but with additional methods inspired by Rust's `HashMap`. |
| `Range` | A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence[T]") protocol. |
| `Seq` | Represent an in memory `Sequence`. |
| `Set` | `Set` represents an in-memory **unordered** collection of **unique** elements. |
| `SetMut` | A mutable, unordered collection of unique elements. |
| `Vec` | Represent a mutable sequence of elements. |

## `Dict[K, V]`

Bases: `PyoMutableMapping[K, V]`, `PyoReversible[K]`, `KwargsWrapper[object, dict[str, object], Dict[str, object]]`

```

              flowchart TD
              pyochain.builtins.Dict[Dict]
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

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.builtins.Dict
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
                




                pyochain.abc._sequences.PyoReversible --> pyochain.builtins.Dict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.constructors.KwargsWrapper --> pyochain.builtins.Dict
                                pyochain.constructors.FromKwargs --> pyochain.constructors.KwargsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromKwargs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.KwargsWrapper
                



              click pyochain.builtins.Dict href "" "pyochain.builtins.Dict"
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

## `Range`

Bases: `PyoSequence[int]`

```

              flowchart TD
              pyochain.builtins.Range[Range]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.builtins.Range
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
                





              click pyochain.builtins.Range href "" "pyochain.builtins.Range"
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

A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence[T]") protocol.

Behaves identically to Python's built-in range type.

> [!NOTE]
>
> **Example**
>
> ```
> r = Range(1, 6, 2)
> assert r == Range(1, 6, 2)
> assert r.iter().collect(Seq) == Seq(1, 3, 5)
> assert r.rev().collect(Seq) == Seq(5, 3, 1)
> names = ("alice", "bob", "CHARLIE", "dave")
> indexed_names = (
>     Range(100)
>     .iter()
>     .zip(names)
>     .map_star(lambda i, n: (n.title(), i))
>     .collect(Dict)
> )
> assert indexed_names == Dict(Alice=0, Bob=1, Charlie=2, Dave=3)
> assert tuple(Range(5)) == (0, 1, 2, 3, 4)
> assert tuple(Range(1, 5)) == (1, 2, 3, 4)
> assert tuple(Range(1, 5, 2)) == (1, 3)
> ```

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `start` | `Final[int]` | Final\[int\]: The starting value of the range (inclusive). |
| `stop` | `Final[int]` | Final\[int\]: The ending value of the range (exclusive). |
| `step` | `Final[int]` | Final\[int\]: The step size between values in the range. Defaults to 1. |

### `start: Final[int]`

Final\[int\]: The starting value of the range (inclusive).

### `stop: Final[int]`

Final\[int\]: The ending value of the range (exclusive).

### `step: Final[int]`

Final\[int\]: The step size between values in the range. Defaults to 1.

## `Seq[T]`

Bases: `PyoSequence[T]`, `ArgsWrapper[object, tuple[object, ...], Seq[object]]`

```

              flowchart TD
              pyochain.builtins.Seq[Seq]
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
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._sequences.PyoSequence --> pyochain.builtins.Seq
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.builtins.Seq
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.builtins.Seq href "" "pyochain.builtins.Seq"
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
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

Represent an in memory `Sequence`.

Implements the `Sequence` Protocol from `collections.abc`, as well as [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence[T]").

The underlying data structure is an immutable `tuple`, hence the memory efficiency is better than a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec> "            Vec[T]").

Class Type Parameters:

<table>       <thead>         <tr>           <th>Name</th>           <th>Bound or Constraints</th>           <th>Description</th>           <th>Default</th>         </tr>       </thead>       <tbody>           <tr class="doc-section-item">             <td> <h3 class="doc doc-heading doc-heading-type_parameter" id="pyochain.builtins.Seq[T]">                  <code>T</code> </h3>            </td>             <td>             </td>             <td>               <div class="doc-md-description">                 <p>The type of the individual elements in the <code>Seq</code>.</p>               </div>             </td>             <td>                 <em>required</em>             </td>           </tr>       </tbody>     </table>

> [!TIP]
>
> `Seq(tuple)` is preferred over `Seq(list)` as this is a no-copy operation (Python optimizes `tuple` creation from another `tuple`).
>
> If you have an existing `list`, consider using [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec> "            Vec[T]") instead to avoid unnecessary copying.
>
> If you need immediate iteration anyway, you can directly use [`iterator.from_iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/iterator/index.md#pyochain.iterator.from_iter> "            from_iter[T](iterable: Iterable[T]) -> Iter[T]") instead.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Seq` instance. |
| `__lt__` | Return True if *self* is less than value, False otherwise. |
| `repeat` | Repeat the `Seq` **n** times and return a new `Seq`. |
| `concat` | Concatenate another `Seq` or `tuple` to **self** and return a new `Seq`. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__() -> Self
```

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

Create a new `Seq` instance.

If no arguments are provided, an empty `Seq` is created.

Passing a `tuple` or another `Seq` will not copy the underlying data.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial data to populate the `Seq` with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to include in the `Seq`. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Seq` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> py_tuple = (1, 2, 3)
> # Create a Seq from an iterable
> assert Seq(iter(py_tuple)) == py_tuple
>
> # Create a Seq from individual elements
> assert Seq(1, 2, 3) == py_tuple
>
> # Create a Seq from a tuple without copying
> seq3 = Seq(py_tuple)
> assert id(seq3[0]) == id(py_tuple[0])
>
> # Create an empty Seq
> assert Seq() == Seq([]) == Seq(()) == ()
> ```

### `__lt__[S](value: IntoSeq[S]) -> bool`

Return True if *self* is less than value, False otherwise.

Raises `TypeError` if value is not a `Seq` or a `tuple`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `IntoSeq[S]` | The value to compare against. Can be a `Seq` or a `tuple`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if *self* is less than value, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Seq(1, 2, 3)
> s2 = Seq(1, 2, 4)
> assert s1 < s2
> assert not s1 < (1, 2, 3)
> try:
>     res = Ok(s1 < [1, 2, 3])
> except TypeError as e:
>     res = Err(e)
> assert res.is_err()
> assert res.map_err(lambda e: isinstance(e, TypeError)).unwrap_err()
> ```

### `repeat(n: int) -> Self`

Repeat the `Seq` **n** times and return a new `Seq`.

This is equivalent to `tuple_1 * n` for standard tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The new `Seq` after repetition. |

> [!NOTE]
>
> **Example**
>
> ```
> s = Seq(1, 2, 3)
> assert s.repeat(2) == Seq(1, 2, 3, 1, 2, 3)
> ```

### `concat[O](other: IntoSeq[O]) -> Seq[T | O]`

Concatenate another `Seq` or `tuple` to **self** and return a new `Seq`.

This is equivalent to `tuple_1 + tuple_2` for standard tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoSeq[O]` | The other `Seq` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Seq[T \| O]` | The new `Seq` after concatenation. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Seq(1, 2, 3)
> s2 = (4, 5, 6)  # Can also concatenate a standard tuple
> s3 = s1.concat(s2)
> assert s3 == Seq(1, 2, 3, 4, 5, 6)
> ```

## `Set[T]`

Bases: `PyoSet[T]`, `ArgsWrapper[object, frozenset[object], Set[object]]`

```

              flowchart TD
              pyochain.builtins.Set[Set]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._set.PyoSet --> pyochain.builtins.Set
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.builtins.Set
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.builtins.Set href "" "pyochain.builtins.Set"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

`Set` represents an in-memory **unordered** collection of **unique** elements.

Implements the `collections::abc::Collection` Protocol, so it can be used as a standard immutable collection.

The underlying data structure is a `frozenset`.

> [!TIP]
>
> `Set(frozenset)` is a no-copy operation since Python optimizes this under the hood.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Set` instance. |
| `__and__` | Return self&value. |
| `__or__` | Return self\|value. |
| `__sub__` | Return self-value. |
| `__xor__` | Return self^value. |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__ge__` | Return self\>=value. |
| `__gt__` | Return self\>value. |
| `isdisjoint` | Return True if two sets have a null intersection. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
```

Create a new `Set` instance.

If not arguments are provided, an empty `Set` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial elements to populate the set with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to add to the set. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Set` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> data = (0, 1, 2, 3)
>
> # Create a `Set` from an iterable
> assert Set(data) == Set(Range(0, 4)) == frozenset(data)
>
> # Create a `Set` from a single, non-iterable element
> assert Set(1) == Set((1,)) == Set([1]) == frozenset([1])
>
> # Create a `Set` from multiple elements
> assert Set(0, 1, 2, 3) == Set(data)
>
> # Create an empty `Set`
> assert Set() == Set([]) == Set(()) == frozenset()
> assert repr(Set()) == "Set()"
>
> # If you already have a `frozenset`, you can use it directly without copying:
> fs = frozenset(data)
> s2 = Set(fs)
> assert s2 == Set(data)
> find_one: Callable[[object], bool] = lambda x: x == 0
> a = s2.iter().find(find_one).unwrap()
> b = iterator.from_iter(fs).find(find_one).unwrap()
> assert a is b
> ```

### `__and__(value: Iterable[object]) -> Self`

Return self&value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to perform the intersection with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new instance of the same class containing the intersection of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 & s2
> assert s3 == Set(2, 3)
> ```

### `__or__[S](value: Iterable[S]) -> Set[T | S]`

Return self|value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Set[T \| S]` | A new `Set` instance containing the union of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(3, 4, 5)
> s3 = s1 | s2
> assert s3 == Set(1, 2, 3, 4, 5)
> ```

### `__sub__(value: Iterable[object]) -> Self`

Return self-value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to perform the difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new instance of the same class containing the difference of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 - s2
> assert s3 == Set(1)
> ```

### `__xor__[S](value: Iterable[S]) -> Set[T | S]`

Return self^value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Set[T \| S]` | A new `Set` instance containing the symmetric difference of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(2, 3, 4)
> s3 = s1 ^ s2
> assert s3 == Set(1, 4)
> ```

### `__le__(value: AbstractSet[object]) -> bool`

Return self\<=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2)
> s2 = Set(1, 2, 3)
> assert s1 <= s2
> assert not s2 <= s1
> ```

### `__lt__(value: AbstractSet[object]) -> bool`

Return self\<value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2)
> s2 = Set(1, 2, 3)
> assert s1 < s2
> assert not s2 < s1
> ```

### `__ge__(value: AbstractSet[object]) -> bool`

Return self\>=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(1, 2)
> assert s1 >= s2
> assert not s2 >= s1
> ```

### `__gt__(value: AbstractSet[object]) -> bool`

Return self\>value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = Set(1, 2, 3)
> s2 = Set(1, 2)
> assert s1 > s2
> assert not s2 > s1
> ```

### `isdisjoint(s: Iterable[object]) -> bool`

Return True if two sets have a null intersection.

## `SetMut[T]`

Bases: `PyoMutableSet[T]`, `ArgsWrapper[object, set[object], SetMut[object]]`

```

              flowchart TD
              pyochain.builtins.SetMut[SetMut]
              pyochain.abc._mutable_set.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.builtins.SetMut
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.builtins.SetMut
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.builtins.SetMut href "" "pyochain.builtins.SetMut"
              click pyochain.abc._mutable_set.PyoMutableSet href "" "pyochain.abc._mutable_set.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

A mutable, unordered collection of unique elements.

Unlike [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_set/index.md#pyochain.builtins._set.Set> "            Set[T]") which is immutable, `SetMut` allows in-place modification of elements.

Implement the `collections::abc::MutableSet` interface, so elements can be modified in place, and passed to any function/object expecting a standard mutable `set`.

Underlying data structure is a `set`.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SetMut` instance. |
| `__and__` | Return self&value. |
| `__iand__` | Return self&=value. |
| `__or__` | Return self\|value. |
| `__ior__` | Return self\|=value. |
| `__sub__` | Return self-value. |
| `__isub__` | Return self-=value. |
| `__xor__` | Return self^value. |
| `__ixor__` | Return self^=value. |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__ge__` | Return self\>=value. |
| `__gt__` | Return self\>value. |
| `add` | Add an element to **self**. |
| `copy` | Create a shallow copy of the underlying `set`. |
| `discard` | Remove an element from **self** if it is a member. |
| `intersection_update` | Update the set, keeping only elements found in it and `s`. |
| `isdisjoint` | Return True if two sets have a null intersection. |
| `remove` | Remove an element from a set; it must be a member. |
| `symmetric_difference_update` | Update the set, keeping only elements found in either set, but not in both. |
| `update` | Update the set, adding elements from `s`. |
| `difference_update` | Update the set, removing elements found in `s`. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
```

Create a new `SetMut` instance.

If no arguments are provided, an empty `SetMut` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Initial elements to populate the set with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to add to the set. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SetMut` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> data = (0, 1, 2, 3)
>
> # Create a `SetMut` from an iterable
> assert SetMut(data) == SetMut(range(0, 4)) == set(data)
>
> # Create a `SetMut` from a single, non-iterable element
> assert SetMut(1) == SetMut((1,)) == SetMut([1]) == set([1])
>
> # Create a `SetMut` from multiple elements
> assert SetMut(0, 1, 2, 3) == SetMut(data)
>
> # Create an empty `SetMut`
> assert SetMut() == SetMut([]) == SetMut(()) == set()
> assert repr(SetMut()) == "SetMut()"
> ```

### `__and__(value: Iterable[object]) -> SetMut[T]`

Return self&value.

### `__iand__(value: Iterable[object]) -> SetMut[T]`

Return self&=value.

### `__or__[S](value: Iterable[S]) -> SetMut[T | S]`

Return self|value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T \| S]` | A new `SetMut` instance containing the union of the two sets. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s3 = s1 | s2
> assert s3 == SetMut(1, 2, 3, 4, 5)
> ```

### `__ior__(value: Iterable[T]) -> SetMut[T]`

Return self|=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[T]` | The iterable to perform the union with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the union operation. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s1 |= s2
> assert s1 == SetMut(1, 2, 3, 4, 5)
> ```

### `__sub__(value: Iterable[object]) -> SetMut[T]`

Return self-value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to subtract. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | A new `SetMut` instance containing the result of the subtraction. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(2, 3, 4)
> s3 = s1 - s2
> assert s3 == SetMut(1)
> ```

### `__isub__(value: Iterable[object]) -> SetMut[T]`

Return self-=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[object]` | The iterable to subtract. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the subtraction operation. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(2, 3, 4)
> s1 -= s2
> assert s1 == SetMut(1)
> ```

### `__xor__[S](value: Iterable[S]) -> SetMut[T | S]`

Return self^value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[S]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T \| S]` | A new `SetMut` instance containing the result of the symmetric difference. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s3 = s1 ^ s2
> assert s3 == SetMut(1, 2, 4, 5)
> ```

### `__ixor__(value: Iterable[T]) -> SetMut[T]`

Return self^=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Iterable[T]` | The iterable to perform the symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `SetMut[T]` | The current instance after performing the symmetric difference operation. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(3, 4, 5)
> s1 ^= s2
> assert s1 == SetMut(1, 2, 4, 5)
> ```

### `__le__(value: AbstractSet[object]) -> bool`

Return self\<=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2)
> s2 = SetMut(1, 2, 3)
> assert s1 <= s2
> assert not s2 <= s1
> ```

### `__lt__(value: AbstractSet[object]) -> bool`

Return self\<value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper subset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2)
> s2 = SetMut(1, 2, 3)
> assert s1 < s2
> assert not s2 < s1
> ```

### `__ge__(value: AbstractSet[object]) -> bool`

Return self\>=value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(1, 2)
> assert s1 >= s2
> assert not s2 >= s1
> ```

### `__gt__(value: AbstractSet[object]) -> bool`

Return self\>value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `Set[object]` | The set to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if self is a proper superset of value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> s1 = SetMut(1, 2, 3)
> s2 = SetMut(1, 2)
> assert s1 > s2
> assert not s2 > s1
> ```

### `add(value: T) -> None`

Add an element to **self**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The element to add. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> s = SetMut("a", "b")
> s.add("c")
> assert s.iter().sort() == Vec("a", "b", "c")
> ```

### `copy() -> Self`

Create a shallow copy of the underlying `set`.

Returns:

| Type | Description |
| --- | --- |
| `Self` | A shallow copy of the underlying `set`. |

> [!NOTE]
>
> **Example**
>
> ```
> s = SetMut("a", "b")
> s_copy = s.copy()
> s_copy.add("c")
> assert not "c" in s
> assert "c" in s_copy
> ```

### `discard(value: T) -> None`

Remove an element from **self** if it is a member.

Unlike [`SetMut::remove`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_set/index.md#pyochain.builtins._set.SetMut.remove> "            remove(element: T) -> None"), this method does not raise an exception when an element is missing from the set.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The element to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> s = SetMut("a", "b", "c")
> s.discard("b")
> assert s.iter().sort() == Vec("a", "c")
> ```

### `intersection_update(s: Iterable[object]) -> None`

Update the set, keeping only elements found in it and `s`.

### `isdisjoint(s: Iterable[object]) -> bool`

Return True if two sets have a null intersection.

### `remove(element: T) -> None`

Remove an element from a set; it must be a member.

If the element is not a member, raise a KeyError.

### `symmetric_difference_update(s: Iterable[T]) -> None`

Update the set, keeping only elements found in either set, but not in both.

### `update(s: Iterable[T]) -> None`

Update the set, adding elements from `s`.

### `difference_update(s: Iterable[object]) -> None`

Update the set, removing elements found in `s`.

## `Vec[T]`

Bases: `PyoMutableSequence[T]`, `ArgsWrapper[object, list[object], Vec[object]]`

```

              flowchart TD
              pyochain.builtins.Vec[Vec]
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
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.builtins.Vec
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.builtins.Vec
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.builtins.Vec href "" "pyochain.builtins.Vec"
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
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

Represent a mutable sequence of elements.

Implement `collections::abc::MutableSequence`, and pyochain's [`PyoMutableSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoMutableSequence> "            PyoMutableSequence[T]") ABC.

Unlike [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Seq> "            Seq[T]") which is immutable, `Vec` allows in-place modification of elements.

As such, `Vec` is more suitable when you need to build up a collection incrementally, or when you need to perform many modifications on the collection.

On the other hand, [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/index.md#pyochain.builtins.Seq> "            Seq[T]") is more memory efficient when you have a fixed collection that doesn't require modification.

This is due to the fact that CPython don't have to allocate extra space to account for potential future modifications.

It uses a `list` as the underlying data structure, so it has the same performance characteristics regarding indexing, slicing, and iteration.

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Vec` instance. |
| `copy` | Return a shallow copy of the `Vec`. |
| `repeat` | Repeat the elements of the `Vec` **n** times and return a new `Vec`. |
| `repeat_mut` | Repeat the elements of the `Vec` in place. |
| `insert` | Inserts an element at position index within the vector, shifting all elements after it to the right. |
| `sort` | Sort the elements of the `Vec` in place. |
| `sort_by` | Sort the elements of the `Vec` in place with a key function. |
| `concat` | Concatenate another `Vec` or `list` to **self** and return a new `Vec`. |
| `concat_mut` | Concatenate another `Vec` or `list` to **self** in place. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__() -> Self
```

```
__new__(data: Iterable[T]) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

Create a new `Vec` instance.

If not arguments are provided, an empty `Vec` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | The data to initialize the `Vec` with. Defaults to `()`. | `()` |
| `*more` | `T` | Additional elements to include in the `Vec`. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Vec` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> py_list = [1, 2, 3]
>
> # Create a Vec from an iterable
> assert Vec(iter(py_list)) == Vec(py_list)
> # Create a Vec from individual elements
> assert Vec(1, 2, 3) == py_list
> # Create an empty Vec
> assert Vec() == Vec([]) == Vec(()) == []
> # Creating a Vec from a list will copy the underlying data
> vec = Vec(py_list)
> vec[0] = 10
> assert py_list == [1, 2, 3]
> ```

### `copy() -> Self`

Return a shallow copy of the `Vec`.

This is equivalent to `list_1.copy()` for standard lists.

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Vec` instance with the same elements. |

> [!NOTE]
>
> **Example**
>
> ```
> v1 = Vec(1, 2, 3)
> v2 = v1.copy()
> assert v2 == Vec(1, 2, 3)
> assert v1 is not v2
> ```

### `repeat(n: int) -> Vec[T]`

Repeat the elements of the `Vec` **n** times and return a new `Vec`.

This is equivalent to `list_1 * n` for standard lists.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Vec[T]` | The new `Vec` after repetition. |

**See Also**

[`Vec::repeat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec.repeat_mut> "            repeat_mut(n: int) -> Self") which modifies the `Vec` in place.

> [!NOTE]
>
> **Example**
>
> ```
> v = Vec(1, 2, 3).repeat(2)
> assert v == Vec(1, 2, 3, 1, 2, 3)
> ```

### `repeat_mut(n: int) -> Self`

Repeat the elements of the `Vec` in place.

This is equivalent to `list_1 *= n` for standard lists.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of times to repeat the elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Vec` after repetition (self). |

**See Also**

[`Vec::repeat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec.repeat> "            repeat(n: int) -> Vec[T]") which returns a new `Vec` (copy).

> [!NOTE]
>
> **Example**
>
> ```
> vec = Vec(1, 2, 3).repeat_mut(2)
> assert vec == Vec(1, 2, 3, 1, 2, 3)
> ```

### `insert(index: int, value: T) -> None`

Inserts an element at position index within the vector, shifting all elements after it to the right.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int` | Position where to insert the element. | *required* |
| `value` | `T` | The element to insert. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> vec = Vec("a", "b", "c")
> vec.insert(1, "d")
> assert vec == Vec("a", "d", "b", "c")
> vec.insert(4, "e")
> assert vec == Vec("a", "d", "b", "c", "e")
> ```

### `sort[U: SupportsRichComparison](*, reverse: bool = False) -> Vec[U]`

Sort the elements of the `Vec` in place.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `reverse` | `bool` | If `True`, sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Vec[U]` | The sorted `Vec` instance (self). |

> [!NOTE]
>
> **Example**
>
> ```
> x = Vec(3, 1, 2).sort()
> assert x == Vec(1, 2, 3)
> ```

### `sort_by(key: Callable[[T], SupportsRichComparison], *, reverse: bool = False) -> Self`

Sort the elements of the `Vec` in place with a key function.

The `key` function is applied to each element before sorting, and the results are used for comparison.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], SupportsRichComparison]` | function to extract a comparison key from each element. | *required* |
| `reverse` | `bool` | If True, sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The sorted `Vec` instance (self). |

> [!NOTE]
>
> **Example**
>
> ```
> x = Vec("3", "1", "2").sort_by(int)
> y = Vec("1", "2", "3")
> assert x == y
> ```

### `concat(other: IntoVec[T]) -> Vec[T]`

Concatenate another `Vec` or `list` to **self** and return a new `Vec`.

> [!NOTE]
>
> This is equivalent to `list_1 + list_2` for standard lists.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoVec[T]` | The other `Vec` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Vec[T]` | The new `Vec` after concatenation. |

**See Also**

[`Vec::concat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec.concat_mut> "            concat_mut(other: IntoVec[T]) -> Self") which modifies **self** in place.

> [!NOTE]
>
> **Example**
>
> ```
> v1 = Vec(1, 2, 3)
> v2 = [4, 5, 6]  # Can also concatenate a standard list
> expected = Vec(1, 2, 3, 4, 5, 6)
> v3 = v1.concat(v2)
> assert v3 == expected
> v1.clear()  # Clean up the original vec
> assert v1 == Vec()
> # New vec remains unaffected
> assert v3 == expected
> ```

### `concat_mut(other: IntoVec[T]) -> Self`

Concatenate another `Vec` or `list` to **self** in place.

This is equivalent to `list_1 += list_2` for standard lists.

> [!WARNING]
>
> This method modifies the `Vec` in place and returns the same instance for chaining.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `IntoVec[T]` | The other `Vec` to concatenate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | The modified `Vec` after concatenation (self). |

**See Also**

- [`concat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/builtins/_vec/index.md#pyochain.builtins._vec.Vec.concat> "            concat(other: IntoVec[T]) -> Vec[T]") which returns a new `Vec` (copy).
- [`extend`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoMutableSequence.extend> "            extend(values: Iterable[T]) -> None") which can take any `Iterable`.

> [!NOTE]
>
> **Example**
>
> ```
> v1 = Vec(1, 2, 3)
> v2 = [4, 5, 6]  # Can also concatenate a standard list
> expected = Vec(1, 2, 3, 4, 5, 6)
> assert v1.concat_mut(v2) == expected
> assert v1 == expected
> ```
