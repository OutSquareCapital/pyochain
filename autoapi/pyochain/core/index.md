# `pyochain.core`

Type Aliases:

| Name | Description |
| --- | --- |
| `Option` | Type `Option[T]` represents an optional value. |
| `Result` | Type union representing the two variants of `Result`, [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

Classes:

| Name | Description |
| --- | --- |
| `Dict` | A `Dict` is a key-value store similar to Python's built-in `dict`, but with additional methods inspired by Rust's `HashMap`. |
| `Iter` | Concrete implementation for `abc::PyoIterator`. |
| `Peekable` | An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`. |
| `Null` | Option variant representing the absence of a value. |
| `OptionType` | OptionType is the common interface for an optional value. |
| `OptionUnwrapError` | Raised when calling `unwrap` or `expect` on a [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Null> "            Null"). |
| `Some` | Option variant representing the presence of a value. |
| `Range` | A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence") protocol. |
| `Err` | Represents an error value. |
| `Ok` | Represents a successful value. |
| `ResultType` | This is the base Protocol defined for returning and propagating errors. |
| `ResultUnwrapError` | Raised when calling `unwrap` or `expect` on an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), or `unwrap_err` or `expect_err` on an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |
| `Seq` | Represent an in memory `Sequence`. |
| `Set` | `Set` represents an in-memory **unordered** collection of **unique** elements. |
| `SetMut` | A mutable, unordered collection of unique elements. |
| `SliceView` | A zero-copy, composable slice view over any `collections::abc::Sequence`. |
| `Vec` | Represent a mutable sequence of elements. |

Functions:

| Name | Description |
| --- | --- |
| `option` | Creates an [`Option[V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Option> "            Option[T] = Some[T] \| Null[T]") from a value that may be `None`. |
| `then_if_some` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]") based on the truthiness of a value. |
| `then_if_true` | Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]") based on a **predicate** condition on the provided **value**. |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `NONE` | `Final[Null[Any]]` | Singleton instance representing the absence of a value. |

## `NONE: Final[Null[Any]] = ...`

Singleton instance representing the absence of a value.

This is the only instance of [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Null> "            Null") who exists, and is similar to the logic used by `None` in standard Python.

This allows you to improve performance by avoiding unnecessary calls to `Null::__new__`.

> [!WARNING]
>
> Reassigning this variable is not recommended.

## `Option[T] = Some[T] | Null[T]`

Type `Option[T]` represents an optional value.

See [`OptionType`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.OptionType> "            OptionType") for more details.

## `Result[T, E] = Ok[T, E] | Err[T, E]`

Type union representing the two variants of `Result`, [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

See the [`ResultType`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol for documentation on the methods available on `Result`, and the behavior of each variant.

## `Dict`

Bases: `PyoMutableMapping[K, V]`, `PyoReversible[K]`, `KwargsWrapper[K, V]`

```

              flowchart TD
              pyochain.core.Dict[Dict]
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

                              pyochain.abc._mappings.PyoMutableMapping --> pyochain.core.Dict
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
                




                pyochain.abc._sequences.PyoReversible --> pyochain.core.Dict
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.constructors.KwargsWrapper --> pyochain.core.Dict
                                pyochain.constructors.FromKwargs --> pyochain.constructors.KwargsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromKwargs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.KwargsWrapper
                



              click pyochain.core.Dict href "" "pyochain.core.Dict"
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

### `__new__(iterable: DictConvertible[K, V] = (), /, **kwargs: V) -> Self`

```
__new__(iterable: DictConvertible[K, V]) -> Dict[K, V]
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
| `Self` | A new `Dict` instance containing the provided key-value pairs. |

**See Also**

- [`wrap`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/constructors/index.md#pyochain.constructors.Wrapper.wrap> "            wrap[W](wrapped: Iterable[W]) -> Wrapper[W]           abstractmethod       staticmethod   "): Create a `Dict` from an existing dictionary, no-copy.
- [`of`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/constructors/index.md#pyochain.constructors.FromKwargs.of> "            of[E](**elements: E) -> FromKwargs[str, E]           abstractmethod       staticmethod   "): Create a `Dict` from keyword arguments.
- [`Dict::from_object`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_dict/index.md#pyochain.core._dict.Dict.from_object> "            from_object(obj: object) -> Dict[str, object]           staticmethod   "): Create a `Dict` from an object's `__dict__` attribute, no-copy.

> [!NOTE]
>
> **Example**
>
> The most straightforward way to create a `Dict` is from a standard Python `dict`.
>
> This will copy the data, just like the built-in `dict` constructor.
>
> ```
> from pyochain import Dict
>
> py_dict = {1: "a", 2: "b"}
> pyochain_dict = Dict(py_dict)
> assert pyochain_dict == Dict({1: "a", 2: "b"})
> ```
>
> Another common case is when you have an iterable of key-value pairs, such as the one returned by `dict::items`, or an `Iterator` of tuples.
>
> ```
> from pyochain import Dict, Iter, Seq
>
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
> from pyochain import Dict
>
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

### `from_keys[K1, V1](keys: Iterable[K1], value: V1 = None) -> Dict[K1, V1]`

Create a `Dict` from an iterable of keys, all mapped to the same value.

This is the equivalent of `dict.fromkeys`, but returns a `Dict` instance.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `keys` | `Iterable[K1]` | An iterable of keys to include in the mapping. | *required* |
| `value` | `V1` | The value that each key will be mapped to. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Dict[K1, V1]` | A new `Dict` instance containing the specified keys and value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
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
> from pyochain import Dict, Some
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
> from pyochain import Dict
>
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

- [`Dict::union_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_dict/index.md#pyochain.core._dict.Dict.union_mut> "            union_mut(other: SupportsKeysAndGetItem[K, V] | Iterable[tuple[K, V]]) -> Self"): Merge another mapping into `Self` in-place.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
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

- [`Dict::union`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_dict/index.md#pyochain.core._dict.Dict.union> "            union[T1, T2](other: IntoDict[T1, T2]) -> Dict[K | T1, V | T2]"): Merge another mapping with `Self` in a new `Dict`.
- [`Dict::update`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMutableMapping.update> "            update(m: object = ..., /, **kwargs: V) -> None") to accept any compatible `Iterable`.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Some
>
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

## `Iter`

Bases: `PyoIterator[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core.Iter[Iter]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]
              pyochain.constructors.ArgsWrapper[ArgsWrapper]
              pyochain.constructors.FromArgs[FromArgs]
              pyochain.constructors.FromIter[FromIter]
              pyochain.constructors.Wrapper[Wrapper]

                              pyochain.abc._iterator.PyoIterator --> pyochain.core.Iter
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.constructors.ArgsWrapper --> pyochain.core.Iter
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core.Iter href "" "pyochain.core.Iter"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
              click pyochain.constructors.ArgsWrapper href "" "pyochain.constructors.ArgsWrapper"
              click pyochain.constructors.FromArgs href "" "pyochain.constructors.FromArgs"
              click pyochain.constructors.FromIter href "" "pyochain.constructors.FromIter"
              click pyochain.constructors.Wrapper href "" "pyochain.constructors.Wrapper"
            
```

Concrete implementation for `abc::PyoIterator`.

Can be instantiated from any `Iterable` (like lists, sets, generators, etc.) efficiently (it only calls the builtin `iter()` on the input).

As such, creating an `Iter` from an `Iterator` is virtually free.

> [!TIP]
>
> `Iter::__iter__()` returns the underlying wrapped `Iterator`, hence native speed is kept.
>
> i.e `Vec(...).iter().map(f).collect(list)` is as fast as `list(map(f, [...]))`.

**See Also**

[`abc::PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator"): The abstract base class that `Iter` implements.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> data = (0, 1, 2, 3, 4)
>
> assert Iter(data).collect(Seq) == Seq(data)
> iterator = Iter(data)
>
> # First we have a tuple iterator
> assert iterator.__iter__().__class__.__name__ == "tuple_iterator"
>
> # Now we have a map object
> mapped = iterator.map(lambda x: x * 2)
> assert mapped.__iter__().__class__.__name__ == "map"
>
> # We collect it, by default into a Seq
> assert mapped.collect(Seq) == Seq(0, 2, 4, 6, 8)
>
> # iterator is now exhausted
> assert iterator.collect(Seq) == Seq()
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `Iter` instance. |

### `__new__(data: Iterable[T] | T = (), /, *more: T) -> Self`

```
__new__(data: Iterable[T], /, *more: T) -> Self
```

```
__new__(data: T, /, *more: T) -> Self
```

```
__new__() -> Self
```

Create a new `Iter` instance.

If no arguments are provided, an empty `Iterator` is created.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `data` | `Iterable[T] \| T` | Input data to create the `Iter` instance from. | `()` |
| `*more` | `T` | Additional elements to yield from the iterator. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Iter` instance. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Range
>
> data = (0, 1, 2, 3)
>
> # Create an `Iter` from an iterable
> assert Iter(data).collect(tuple) == Iter(Range(0, 4)).collect(tuple) == data
>
> # Create an `Iter` from individual elements
> assert Iter(0, 1, 2, 3).collect(tuple) == Iter(*data).collect(tuple) == data
>
> # Create an empty `Iter`
> assert 0 == Iter().count() == Iter(()).count() == Iter([]).count()
> ```
>
> You can also easily create an `Iter` from a generator expression:
>
> ```
> from pyochain import Iter, Seq
>
> gen_expr = (x * x for x in range(5))
> assert Iter(gen_expr).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```
>
> Or from a generator function:
>
> ```
> from pyochain import Iter
>
> def gen_func():
>     for x in range(5):
>         yield x * x
>
> assert Iter(gen_func()).collect(Seq) == Seq(0, 1, 4, 9, 16)
> ```

## `Peekable`

Bases: `PyoIterator[T]`

```

              flowchart TD
              pyochain.core.Peekable[Peekable]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.core.Peekable
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.core.Peekable href "" "pyochain.core.Peekable"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

An `Iterator` whose next value can be read without consuming it, returned by `PyoIterator::peekable`.

Methods:

| Name | Description |
| --- | --- |
| `peek` | Returns the [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") value without advancing the `Iterator`. |
| `next_if` | Consume and return the next value of this iterator if a condition is `True`. |
| `next_if_eq` | Return the next item if it is equal to expected. |
| `next_if_map` | Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |

### `peek() -> Option[T]`

Returns the [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") value without advancing the `Iterator`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if available, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the iteration is over. |

Examples:

Peek at the next value of an iterator without consuming it.

```
from pyochain import Range, Some

iterator = Range(5).iter().peekable()

# Peek at the first item of the iterator without consuming it.
assert iterator.peek() == Some(0)

# The next item returned is still 0, as we haven't consumed it yet.
assert iterator.next() == Some(0)

# Now the next item returned is 1, as we have consumed the first item.
assert iterator.next() == Some(1)
```

### `next_if(func: Callable[[T], bool]) -> Option[T]`

Consume and return the next value of this iterator if a condition is `True`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], bool]` | A function that takes the next value and returns a boolean. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if the condition is true, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the condition is false or the iteration is over. |

Examples:

Consume a number if it's equal to 0.

```
from pyochain import Range, Some

iterator = Range(5).iter().peekable()

# The first item of the iterator is 0; consume it.
assert iterator.next_if(lambda x: x == 0) == Some(0)

# The next item returned is now 1, so `next_if` will return `None`.
assert iterator.next_if(lambda x: x == 0).is_none()

# `next_if` retains the next item if the predicate evaluates to `false` for it.
assert iterator.next() == Some(1)
```

Consume any number less than 10.

```
iterator = Range(1, 20).iter().peekable()

# Consume all numbers less than 10
while iterator.next_if(lambda x: x < 10).is_some():
    pass

# The next value returned will be 10
assert iterator.next() == Some(10)
```

### `next_if_eq(expected: object) -> Option[T]`

Return the next item if it is equal to expected.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `expected` | `object` | The value to compare the next item against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next value wrapped in `Some(T)` if it is equal to expected, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if it is not equal or the iteration is over. |

> [!NOTE]
>
> **Example**
>
> Consume a number if it's equal to 0.
>
> ```
> from pyochain import Range, Some
>
> iterator = Range(5).iter().peekable()
>
> # The first item of the iterator is 0; consume it.
> assert iterator.next_if_eq(0) == Some(0)
>
> # The next item returned is now 1, so `next_if_eq` will return `None`.
> assert iterator.next_if_eq(0).is_none()
>
> # `next_if_eq` retains the next item if it was not equal to `expected`.
> assert iterator.next() == Some(1)
> ```

### `next_if_map[S, R](f: Callable[[S], Result[R, S]]) -> Option[R]`

Consumes the next value of this `Iterator` and applies a function *f* on it, returning the result if the closure returns [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Otherwise if the closure returns [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") the value is put back for the next iteration.

The content of the `Err` variant is typically the original value of the closure, but this is not required.

If a different value is returned, the next [`peek()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_iterators/index.md#pyochain.core._iterators.Peekable.peek> "            peek() -> Option[T]") or [`next()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.next> "            next() -> Option[T]") call will result in this new value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[S], Result[R, S]]` | A function that takes the next value and returns a Result. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function wrapped in `Some(R)` if the function returns `Ok(R)`, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the function returns `Err(S)` or the iteration is over. |

Examples:

Parse the leading decimal number from an iterator of characters.

```
from pyochain import Iter, Option, Some, NONE, Result
import unicodedata

iterator = Iter("125 GOTO 10").peekable()
line_num = 0

def try_parse_digit(c: str) -> Result[int, str]:
    try:
        res = Some(unicodedata.digit(c))
    except ValueError as e:
        res = NONE
    return res.ok_or(c)

digit = iterator.next_if_map(try_parse_digit)
while digit.is_some():
    line_num = line_num * 10 + digit.unwrap()
    digit = iterator.next_if_map(try_parse_digit)

assert line_num == 125
assert iterator.join("") == " GOTO 10"
```

## `Null`

Bases: `OptionType[T]`

```

              flowchart TD
              pyochain.core.Null[Null]
              pyochain.core._option.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._option.OptionType --> pyochain.core.Null
                                pyochain.mixins.Pipe --> pyochain.core._option.OptionType
                



              click pyochain.core.Null href "" "pyochain.core.Null"
              click pyochain.core._option.OptionType href "" "pyochain.core._option.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Option variant representing the absence of a value.

This class or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") can be used interchangeably, as calling `Null()` will always return the singleton instance `NONE`.

For pattern matching, you must use `Null`, as `NONE` isn't special cased by type checkers the same way python `None` is, and thus can't be narrowed to `Null`.

For more documentation, see the [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Option> "            Option[T] = Some[T] | Null[T]") class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Null, NONE, Some, Option
>
> assert Null() is NONE
>
> def is_none(x: Option[int]) -> bool:
>     match x:
>         case Null():
>             return True
>         case Some(_):
>             return False
>
> assert is_none(NONE)
> assert not is_none(Some(42))
> assert is_none(Null())
> ```

## `OptionType`

Bases: `Pipe`, `Protocol`

```

              flowchart TD
              pyochain.core.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.mixins.Pipe --> pyochain.core.OptionType
                


              click pyochain.core.OptionType href "" "pyochain.core.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

OptionType is the common interface for an optional value.

`Option[T]` is the union of [`Some[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") and [`Null[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Null> "            Null"), and represents a value that can only have two states:

- `Some(value)`
- `Null()`.

This is a common type in Rust, and is used to represent values that may be absent.

In python, this is best tought of a an union type `T | None`, but with additional methods to operate on the contained value in a functional style.

`Option[T]` and/or `T | None` types are very useful, as they have a number of uses:

- Initial values
- Union types
- Return value where None is returned on error
- Optional class fields
- Optional function arguments

The fact that `T | None` is a very common pattern in python, but without a dedicated structure/handling, leads to:

- a lot of boilerplate code
- potential bugs (even with type checkers)
- less readable code (where does the None come from? is it expected?).

`Option[T]` instances are commonly paired with pattern matching. This allow to query the presence of a value and take action, always accounting for the None case.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Option, Some, Null
>
> def divide(a: int, b: int) -> Option[int]:
>     if b == 0:
>         return Null()
>     return Some(a // b)
>
> assert divide(10, 2) == Some(5)
> assert divide(10, 0).is_none()
> ```

Methods:

| Name | Description |
| --- | --- |
| `__bool__` | Prevent implicit `Some\|None` value checking in boolean contexts. |
| `__eq__` | Checks if this `Option` and *other* are equal. |
| `flatten` | Flattens a nested `Option`. |
| `map_star` | Maps an `Option[Iterable]` to `Option[U]` by unpacking the iterable into the function. |
| `and_then_star` | Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), unpacking the iterable into the function. |
| `ne` | Checks if two `Option[T]` instances are not equal. |
| `eq` | Checks if two `Option[T]` instances are equal. |
| `is_some` | Returns `True` if the option is a [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value. |
| `is_some_and` | Returns true if the option is a Some and the value inside of it matches a predicate. |
| `is_none` | Returns `True` if the option is a `None` value. |
| `is_none_or` | Returns true if the option is a None or the value inside of it matches a predicate. |
| `unwrap` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value. |
| `expect` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value. |
| `unwrap_or` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or a provided default. |
| `unwrap_or_else` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or computes it from a function. |
| `map` | Maps an `Option[T]` to `Option[U]`. |
| `and_` | Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the option is `NONE`, otherwise returns optb. |
| `or_` | Returns the option if it contains a value, otherwise returns optb. |
| `and_then` | Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise returns `None`. |
| `or_else` | Returns the `Option[T]` if it contains a value, otherwise calls a function and returns the result. |
| `ok_or` | Converts the option to a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]"). |
| `ok_or_else` | Converts the option to a Result. |
| `map_or` | Returns the result of applying a function to the contained value if Some, otherwise returns the default value. |
| `map_or_else` | Returns the result of applying a function to the contained value if Some, otherwise computes a default value. |
| `filter` | Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the option is `NONE`, otherwise calls predicate with the wrapped value. |
| `iter` | Creates an `Iterator` over the optional value. |
| `inspect` | Applies a function to the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value, returning the original `Option`. |
| `unzip` | Unzips an `Option` of a tuple into a tuple of `Option`s. |
| `zip` | Returns an `Option[tuple[T, U]]` containing a tuple of the values if both options are [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |
| `zip_with` | Zips `self` and another `Option` with function `f`. |
| `reduce` | Reduces two options into one, using the provided function if both are Some. |
| `transpose` | Transposes an `Option` of a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") into a `Result` of an `Option`. |
| `xor` | Returns [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") if exactly one of **self**, optb is `Some`, otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |
| `unwrap_or_none` | Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or `None`. |

### `__bool__() -> Never`

Prevent implicit `Some|None` value checking in boolean contexts.

Always raises `TypeError` to prevent implicit `Some|None` value checking, as the `Option` truthiness is ambiguous.

Are we checking the presence or absence of the value, or the truthiness of the contained value?

Use `Option::{is_some, is_none, filter, map_if, or_else}`, and others alike for combining control flow with `Option` values.

Returns:

| Type | Description |
| --- | --- |
| `Never` | Always raises `TypeError`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some
> import pytest
>
> x = Some(42)
> with pytest.raises(TypeError):
>     bool(x)
> ```

### `__eq__(other: object) -> bool`

Checks if this `Option` and *other* are equal.

A plain Python `None` is considered equal to a `pyochain.Null` instance.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are equal, `False` otherwise. |

**See Also**

[`Option::eq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.OptionType.eq> "            eq(other: Option[object]) -> bool") for a type-safe, performant version that only accepts `Option[T]` instances.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(42) == Some(42)
> assert Some(42) != Some(21)
> assert Some(42) != NONE
> assert NONE == NONE
> assert Some(42) != 42
> ```

### `flatten[T1]() -> Option[T1]`

```
flatten[T1]() -> Option[T1]
```

```
flatten[T1]() -> Null[T1]
```

Flattens a nested `Option`.

Converts an `Option[Option[U]]` into an `Option[U]` by removing one level of nesting.

Equivalent to `Option.and_then(lambda x: x)`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T1]` | The flattened option. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(Some(42)).flatten() == Some(42)
> assert Some(NONE).flatten().is_none()
> assert NONE.flatten().is_none()
> ```

### `map_star[*U, R](func: Callable[[*U], R]) -> Option[R]`

Maps an `Option[Iterable]` to `Option[U]` by unpacking the iterable into the function.

Done by applying a function to a contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value, leaving a `None` value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], R]` | The function to apply to the unpacked `Some` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | A new `Option` with the mapped value if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some((2, 3)).map_star(lambda x, y: x + y) == Some(5)
> assert NONE.map_star(lambda x, y: x + y).is_none()
> ```

### `and_then_star[*U, R](func: Callable[[*U], Option[R]]) -> Option[R]`

Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), unpacking the iterable into the function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Option[R]]` | The function to call with the unpacked `Some` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some((2, 3)).and_then_star(lambda x, y: Some(x + y)) == Some(5)
> assert NONE.and_then_star(lambda x, y: Some(x + y)).is_none()
> ```

### `ne(other: Option[object]) -> bool`

Checks if two `Option[T]` instances are not equal.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[object]` | The other `Option[object]` instance to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are not equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(42).ne(Some(21))
> assert not Some(42).ne(Some(42))
> assert Some(42).ne(NONE)
> assert not NONE.ne(NONE)
> ```

### `eq(other: Option[object]) -> bool`

Checks if two `Option[T]` instances are equal.

> [!NOTE]
>
> This method behave similarly to `__eq__`, but only accepts `Option[T]` instances as argument.
>
> This avoids runtime isinstance checks (we check for boolean `is_some()`, which is a simple function call), and is more type-safe.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[object]` | The other `Option[T]` instance to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both instances are equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(42).eq(Some(42))
> assert not Some(42).eq(Some(21))
> assert not Some(42).eq(NONE)
> assert NONE.eq(NONE)
> ```

### `is_some() -> bool`

```
is_some() -> Literal[True]
```

```
is_some() -> Literal[False]
```

Returns `True` if the option is a [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is a `Some` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).is_some()
> assert not NONE.is_some()
> ```

### `is_some_and[**P](predicate: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns true if the option is a Some and the value inside of it matches a predicate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[Concatenate[T, P], bool]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to predicate. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to predicate. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") and the predicate returns `True` for the contained value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> x = Some(2)
> assert x.is_some_and(lambda x: x > 1)
>
> x = Some(0)
> assert not x.is_some_and(lambda x: x > 1)
>
> x = NONE
> assert not x.is_some_and(lambda x: x > 1)
>
> x = Some("hello")
> assert x.is_some_and(lambda x: len(x) > 1)
> ```

### `is_none() -> bool`

```
is_none() -> Literal[False]
```

```
is_none() -> Literal[True]
```

Returns `True` if the option is a `None` value.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is a `_None` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> x = Some(2)
> assert not x.is_none()
> y = NONE
>
> assert y.is_none()
> ```

### `is_none_or[**P](func: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns true if the option is a None or the value inside of it matches a predicate.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[T, P], bool]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to func. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to func. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the option is `None` or the predicate returns `True` for the contained value, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).is_none_or(lambda x: x > 1)
> assert not Some(0).is_none_or(lambda x: x > 1)
> assert NONE.is_none_or(lambda x: x > 1)
> assert Some("hello").is_none_or(lambda x: len(x) > 1)
> ```

### `unwrap() -> T`

```
unwrap() -> Never
```

```
unwrap() -> T
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value.

raises `OptionUnwrapError` if the option is `None`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Some` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, OptionUnwrapError
>
> assert Some("car").unwrap() == "car"
>
> try:
>     NONE.unwrap()
> except OptionUnwrapError as e:
>     assert str(e) == "called `unwrap` on a `None`"
> ```

### `expect(msg: str) -> T`

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value.

Raises an exception with a provided message if the value is `None`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Some` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, OptionUnwrapError
>
> assert Some("value").expect("fruits are healthy") == "value"
>
> try:
>     NONE.expect("fruits are healthy")
> except OptionUnwrapError as e:
>     assert str(e) == "fruits are healthy (called `expect` on a `None`)"
> ```

### `unwrap_or[S](default: S) -> T | S`

```
unwrap_or[S](default: object) -> T
```

```
unwrap_or[S](default: S) -> S
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or a provided default.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `S` | The value to return if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| S` | The contained `Some` value or the provided default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some("car").unwrap_or("bike") == "car"
> assert NONE.unwrap_or("bike") == "bike"
> ```

### `unwrap_or_else[S](f: Callable[[], S]) -> T | S`

```
unwrap_or_else[S](f: Callable[[], object]) -> T
```

```
unwrap_or_else[S](f: Callable[[], S]) -> S
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or computes it from a function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[], S]` | A function that returns a default value if the result is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| S` | The contained `Some` value or the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> k = 10
>
> assert Some(4).unwrap_or_else(lambda: 2 * k) == 4
> assert NONE.unwrap_or_else(lambda: 2 * k) == 20
> ```

### `map[**P, R](f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> Option[R]`

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Some[R]
```

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[R]
```

```
map[**P, R](
    f: Callable[Concatenate[T, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

Maps an `Option[T]` to `Option[U]`.

Done by applying a function to a contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value, leaving a `None` value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], R]` | The function to apply to the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | A new `Option` with the mapped value if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some("Hello, World!").map(len) == Some(13)
> assert NONE.map(len).is_none()
> ```

### `and_[U](optb: Option[U]) -> Option[U]`

```
and_[U](optb: Option[U]) -> Option[U]
```

```
and_[U](optb: Option[U]) -> Null[U]
```

Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the option is `NONE`, otherwise returns optb.

This is similar to [`and_then`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.OptionType.and_then> "            and_then[**P, R](f: Callable[Concatenate[T, P], Option[R]], *args: P.args, **kwargs: P.kwargs) -> Option[R]"), except that the value is passed directly instead of through a closure.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[U]` | The option to return if the original option is `NONE` | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[U]` | `NONE` if the original option is `NONE`, otherwise `optb`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).and_(NONE).is_none()
> assert NONE.and_(Some("foo")).is_none()
> assert Some(2).and_(Some("foo")) == Some("foo")
> assert NONE.and_(NONE).is_none()
> ```

### `or_[S](optb: Option[S]) -> Option[T | S]`

```
or_[S](optb: Option[object]) -> Some[T]
```

```
or_[S](optb: Option[S]) -> Option[S]
```

Returns the option if it contains a value, otherwise returns optb.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[S]` | The option to return if the original option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T \| S]` | The original option if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise `optb`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).or_(NONE) == Some(2)
> assert NONE.or_(Some(100)) == Some(100)
> assert Some(2).or_(Some(100)) == Some(2)
> assert NONE.or_(NONE).is_none()
> ```

### `and_then[**P, R](f: Callable[Concatenate[T, P], Option[R]], *args: P.args, **kwargs: P.kwargs) -> Option[R]`

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[R]
```

```
and_then[**P, R](
    f: Callable[Concatenate[T, P], Option[R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[R]
```

Calls a function if the option is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise returns `None`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], Option[R]]` | The function to call with the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The result of the function if `Some`, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Option
>
> def sq(x: int) -> Option[int]:
>     return Some(x * x)
>
> def nope(x: int) -> Option[int]:
>     return NONE
>
> assert Some(2).and_then(sq).and_then(sq) == Some(16)
> assert Some(2).and_then(sq).and_then(nope).is_none()
> assert Some(2).and_then(nope).and_then(sq).is_none()
> assert NONE.and_then(sq).and_then(sq).is_none()
> ```

### `or_else[S](f: Callable[[], Option[S]]) -> Option[T | S]`

```
or_else[S](f: Callable[[], Option[object]]) -> Some[T]
```

```
or_else[S](f: Callable[[], Option[S]]) -> Option[S]
```

Returns the `Option[T]` if it contains a value, otherwise calls a function and returns the result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[], Option[S]]` | The function to call if the option is `None`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T \| S]` | The original `Option` if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Option
>
> def nobody() -> Option[str]:
>     return NONE
>
> def vikings() -> Option[str]:
>     return Some("vikings")
>
> assert Some("barbarians").or_else(vikings) == Some("barbarians")
> assert NONE.or_else(vikings) == Some("vikings")
> assert NONE.or_else(nobody).is_none()
> ```

### `ok_or[E](err: E) -> Result[T, E]`

```
ok_or[E](err: object) -> Ok[T, E]
```

```
ok_or[E](err: E) -> Err[T, E]
```

Converts the option to a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `err` | `E` | The error value to use if the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | `Ok(v)` if `Some(v)`, otherwise `Err(err)`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Ok
>
> assert Some(1).ok_or("fail").unwrap() == 1
> assert NONE.ok_or("fail").unwrap_err() == "fail"
> ```

### `ok_or_else[E](err: Callable[[], E]) -> Result[T, E]`

```
ok_or_else[E](err: Callable[[], object]) -> Ok[T, E]
```

```
ok_or_else[E](err: Callable[[], E]) -> Err[T, E]
```

Converts the option to a Result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `err` | `Callable[[], E]` | A function returning the error value if the option is NONE. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | Ok(v) if Some(v), otherwise Err(err()). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Ok, Err
>
> assert Some(1).ok_or_else(lambda: "fail").unwrap() == 1
> assert NONE.ok_or_else(lambda: "fail").unwrap_err() == "fail"
> ```

### `map_or[**P, R](default: R, f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Returns the result of applying a function to the contained value if Some, otherwise returns the default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `R` | The default value to return if NONE. | *required* |
| `f` | `Callable[Concatenate[T, P], R]` | The function to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of f(self.unwrap()) if Some, otherwise default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).map_or(0, lambda x: x * 10) == 20
> assert NONE.map_or(0, lambda x: x * 10) == 0
> ```

### `map_or_else[**P, R](default: Callable[[], R], f: Callable[[T], R]) -> R`

Returns the result of applying a function to the contained value if Some, otherwise computes a default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `Callable[[], R]` | A function returning the default value if NONE. | *required* |
| `f` | `Callable[[T], R]` | The function to apply to the contained value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of f(self.unwrap()) if Some, otherwise default(). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).map_or_else(lambda: 0, lambda x: x * 10) == 20
> assert NONE.map_or_else(lambda: 0, lambda x: x * 10) == 0
> ```

### `filter[**P](predicate: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Option[T]`

Returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the option is `NONE`, otherwise calls predicate with the wrapped value.

This function works similar to [`PyoIterator::filter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator.filter> "            filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]") in the sense that we only keep the value if it matches a predicate.

You can imagine the `Option[T]` being an iterator over one or zero elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[Concatenate[T, P], object]` | The predicate to apply to the contained value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to predicate. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to predicate. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | [`Some[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") if predicate returns true (where T is the wrapped value), `NONE` if predicate returns false. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> def is_even(n: int) -> bool:
>     return n % 2 == 0
>
> assert NONE.filter(is_even).is_none()
> assert Some(3).filter(is_even).is_none()
> assert Some(4).filter(is_even) == Some(4)
> ```

### `iter() -> PyoIterator[T]`

Creates an `Iterator` over the optional value.

- If the option is `Some(value)`, the iterator yields `value`.
- If the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "), the iterator yields nothing.

Equivalent to `Iter(self.unwrap())` if [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), or `Iter()` if `NONE`.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the optional value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Iter
>
> assert Some(42).iter().next() == Some(42)
> assert NONE.iter().next().is_none()
> ```

### `inspect[**P](f: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Option[T]`

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Some[T]
```

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Null[T]
```

```
inspect[**P](
    f: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Option[T]
```

Applies a function to the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value, returning the original `Option`.

This allows side effects (logging, debugging, metrics, etc.) on the wrapped value without changing it.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[Concatenate[T, P], object]` | Function to apply to the `Some` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The original option, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Vec
>
> seen = Vec[int]([])
>
> assert Some(2).inspect(lambda x: seen.append(x)) == Some(2)
> assert seen == Vec(2)
>
> assert NONE.inspect(lambda x: seen.append(x)).is_none()
> assert seen == Vec(2)
> ```

### `unzip[S, U]() -> tuple[Option[S], Option[U]]`

```
unzip[S, U]() -> tuple[Some[S], Some[U]]
```

```
unzip[S, U]() -> tuple[Null[S], Null[U]]
```

Unzips an `Option` of a tuple into a tuple of `Option`s.

If the option is `Some((a, b))`, this method returns `(Some(a), Some(b))`. If the option is [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "), it returns `(NONE, NONE)`.

Returns:

| Type | Description |
| --- | --- |
| `tuple[Option[S], Option[U]]` | A tuple containing two options. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some((1, "a")).unzip() == (Some(1), Some("a"))
> assert NONE.unzip() == (NONE, NONE)
> ```

### `zip[U](other: Option[U]) -> Option[tuple[T, U]]`

```
zip[U](other: Some[U]) -> Some[tuple[T, U]]
```

```
zip[U](other: Option[U]) -> Option[tuple[T, U]]
```

Returns an `Option[tuple[T, U]]` containing a tuple of the values if both options are [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[U]` | The other option to zip with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[tuple[T, U]]` | Some((self, other)) if both are Some, otherwise NONE. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(1).zip(Some("a")) == Some((1, "a"))
> assert Some(1).zip(NONE).is_none()
> assert NONE.zip(Some("a")).is_none()
> ```

### `zip_with[U, R](other: Option[U], f: Callable[[T, U], R]) -> Option[R]`

```
zip_with[U, R](
    other: Some[U], f: Callable[[T, U], R]
) -> Some[R]
```

```
zip_with[U, R](
    other: Option[U], f: Callable[[T, U], R]
) -> Option[R]
```

Zips `self` and another `Option` with function `f`.

If `self` is `Some(s)` and other is `Some(o)`, this method returns `Some(f(s, o))`.

Otherwise, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[U]` | The second option. | *required* |
| `f` | `Callable[[T, U], R]` | The function to apply to the unwrapped values. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The resulting option after applying the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from dataclasses import dataclass
> from pyochain import Some, NONE
>
> @dataclass
> class Point:
>     x: float
>     y: float
>
> x = Some(17.5)
> y = Some(42.7)
>
> assert x.zip_with(y, Point) == Some(Point(x=17.5, y=42.7))
> assert x.zip_with(NONE, Point).is_none()
> assert NONE.zip_with(y, Point).is_none()
> ```

### `reduce[O, R](other: Option[O], func: Callable[[T, O], R]) -> Option[R]`

```
reduce[O, R](
    other: Some[O], func: Callable[[T, O], R]
) -> Some[R]
```

```
reduce[O, R](
    other: Null[O], func: Callable[[T, O], R]
) -> Some[T]
```

```
reduce[O, R](
    other: Some[O], func: Callable[[T, O], R]
) -> Some[O]
```

```
reduce[O, R](
    other: Null[O], func: Callable[[T, O], R]
) -> Null[R]
```

```
reduce[O, R](
    other: Option[O], func: Callable[[T, O], R]
) -> Option[T | O | R]
```

Reduces two options into one, using the provided function if both are Some.

If **self** is `Some(s)` and **other** is `Some(o)`, this method returns `Some(func(s, o))`.

Otherwise, if only one of **self** and **other** is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some"), that value is returned.

If both **self** and **other** are [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "), `NONE` is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Option[O]` | The second option. | *required* |
| `func` | `Callable[[T, O], R]` | The function to apply to the unwrapped values. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The resulting option after reduction. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> s12 = Some(12)
> s17 = Some(17)
>
> def add(a: int, b: int) -> int:
>     return a + b
>
> assert s12.reduce(s17, add) == Some(29)
> assert s12.reduce(NONE, add) == Some(12)
> assert NONE.reduce(s17, add) == Some(17)
> assert NONE.reduce(NONE, add).is_none()
>
> def concat(a: str, b: str) -> str:
>     return a + b
>
> a = Some("Hello, ").reduce(Some("World!"), concat)
> assert a == Some("Hello, World!")
> b = Some("I am ").reduce(Some(26), lambda a, b: a + str(b))
> assert b == Some("I am 26")
> ```

### `transpose[S, E]() -> Result[Option[S], E]`

Transposes an `Option` of a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") into a `Result` of an `Option`.

The mapping is as follows:

- `Some(Ok[T])` is mapped to `Ok(Some[T])`
- `Some(Err[E])` is mapped to `Err[E]`
- [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") is mapped to `Ok(NONE)`

Returns:

| Type | Description |
| --- | --- |
| `Result[Option[S], E]` | The transposed result. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, Ok, Err, NONE
>
> assert Some(Ok(5)).transpose().unwrap().unwrap() == 5
> assert NONE.transpose().unwrap().is_none()
> assert Some(Err("error")).transpose().unwrap_err() == "error"
> ```

### `xor[O](optb: Option[object]) -> Option[T]`

```
xor(optb: Null[object]) -> Some[T]
```

```
xor(optb: Some[object]) -> Some[T]
```

```
xor(optb: Some[object]) -> Null[T]
```

```
xor(optb: Null[object]) -> Null[T]
```

```
xor[O](optb: Option[object]) -> Option[T]
```

Returns [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") if exactly one of **self**, optb is `Some`, otherwise returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `optb` | `Option[object]` | The other option to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some` value if exactly one option is `Some`, otherwise `NONE`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE
>
> assert Some(2).xor(NONE).unwrap() == 2
> assert NONE.xor(Some(2)).unwrap() == 2
> assert Some(2).xor(Some(2)).is_none()
> assert NONE.xor(NONE).is_none()
> assert Some("hello").xor(Some(1)).is_none()
> ```

### `unwrap_or_none() -> T | None`

```
unwrap_or_none() -> T
```

```
unwrap_or_none() -> None
```

Returns the contained [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Some> "            Some") value or `None`.

This is a convenience method for interoperability with APIs that use `None` to represent the absence of a value,

e.g. when interacting with standard Python libraries, or external dependencies.

This is **NOT** the recommended use for handling `Option` in any code that can be controlled, as it defeats the purpose of using `Option` for explicit handling of optional values.

Returns:

| Type | Description |
| --- | --- |
| `T \| None` | The contained `Some` value or `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Option, Some, NONE
>
> assert NONE.unwrap_or_none() is None
> assert Some(42).unwrap_or_none() == 42
> ```

## `OptionUnwrapError`

Bases: `RuntimeError`

```

              flowchart TD
              pyochain.core.OptionUnwrapError[OptionUnwrapError]

              

              click pyochain.core.OptionUnwrapError href "" "pyochain.core.OptionUnwrapError"
            
```

Raised when calling `unwrap` or `expect` on a [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Null> "            Null").

## `Some`

Bases: `OptionType[T]`

```

              flowchart TD
              pyochain.core.Some[Some]
              pyochain.core._option.OptionType[OptionType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._option.OptionType --> pyochain.core.Some
                                pyochain.mixins.Pipe --> pyochain.core._option.OptionType
                



              click pyochain.core.Some href "" "pyochain.core.Some"
              click pyochain.core._option.OptionType href "" "pyochain.core._option.OptionType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Option variant representing the presence of a value.

For more documentation, see the [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Option> "            Option[T] = Some[T] | Null[T]") class.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some
>
> assert Some(42).pipe(repr) == "Some(42)"
> assert Some("hello").pipe(repr) == "Some('hello')"
>
> match Some(42):
>     case Some(value):
>         assert value == 42
>     case Null():
>         assert False, "This should never happen"
> ```

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `value` | `Final[T]` | Final\[T\]: The contained value. |

### `value: Final[T]`

Final\[T\]: The contained value.

## `Range`

Bases: `PyoSequence[int]`

```

              flowchart TD
              pyochain.core.Range[Range]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.core.Range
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
                





              click pyochain.core.Range href "" "pyochain.core.Range"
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

A wrapper around the built-in `range` type that implements the [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence") protocol.

Behaves identically to Python's built-in range type.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Dict, Seq
>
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
> ```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Creates a new `Range` instance. |

### `__new__(*args: int) -> Self`

```
__new__(stop: int) -> Self
```

```
__new__(start: int, stop: int, step: int = 1) -> Self
```

Creates a new `Range` instance.

The number of arguments passed will determine the behavior of the range:

```
- 1 => `Range` from 0 to *stop* (exclusive).
- 2 =>  `Range` from *start* (inclusive) to *stop* (exclusive).
- 3 => `Range` from *start* to *stop* with *step*
- 4 or more => Raises a `TypeError`.
```

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*args` | `int` | Start, stop, and step values for the range. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `Range` instance. |

Examples:

```
from pyochain import Range

assert tuple(Range(5)) == (0, 1, 2, 3, 4)
assert tuple(Range(1, 5)) == (1, 2, 3, 4)
assert tuple(Range(1, 5, 2)) == (1, 3)
```

## `Err`

Bases: `ResultType[T, E]`

```

              flowchart TD
              pyochain.core.Err[Err]
              pyochain.core._result.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._result.ResultType --> pyochain.core.Err
                                pyochain.mixins.Pipe --> pyochain.core._result.ResultType
                



              click pyochain.core.Err href "" "pyochain.core.Err"
              click pyochain.core._result.ResultType href "" "pyochain.core._result.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Represents an error value.

One of the two variants of [`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]"), where `E` is the type of the value in `Err`.

For more documentation, see the [`ResultType[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `error` | `Final[E]` | Final\[E\]: The contained error value. |

### `error: Final[E]`

Final\[E\]: The contained error value.

## `Ok`

Bases: `ResultType[T, E]`

```

              flowchart TD
              pyochain.core.Ok[Ok]
              pyochain.core._result.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.core._result.ResultType --> pyochain.core.Ok
                                pyochain.mixins.Pipe --> pyochain.core._result.ResultType
                



              click pyochain.core.Ok href "" "pyochain.core.Ok"
              click pyochain.core._result.ResultType href "" "pyochain.core._result.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

Represents a successful value.

One of the two variants of [`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]"), where `T` is the type of the value in `Ok`.

For more documentation, see the [`ResultType[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType> "            ResultType") Protocol.

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `value` | `Final[T]` | Final\[T\]: The contained successful value. |

### `value: Final[T]`

Final\[T\]: The contained successful value.

## `ResultType`

Bases: `Pipe`, `Protocol`

```

              flowchart TD
              pyochain.core.ResultType[ResultType]
              pyochain.mixins.Pipe[Pipe]

                              pyochain.mixins.Pipe --> pyochain.core.ResultType
                


              click pyochain.core.ResultType href "" "pyochain.core.ResultType"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
            
```

This is the base Protocol defined for returning and propagating errors.

[`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") is a the type union of the two possibles variants of the Protocol:

- [`Ok[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), representing success and containing a value
- [`Err[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), representing error and containing an error value

Functions return `Result` whenever errors are expected and recoverable.

For example, I/O or web requests can fail for many reasons, and using `Result` forces the caller to handle the possibility of failure.

This is directly inspired by Rust's `Result` type, and provides similar functionality for error handling in Python.

> [!NOTE]
>
> Due to Python typing nature, we need to separate both the Protocol definition (`ResultType`), and the type union (`Result`), which is the public facing type that users will interact with.
>
> This separation allows type checkers to flag exhaustive handling of both variants, in `match` statements notably, while avoiding duplicated docstrings and method definitions.

> [!WARNING]
>
> Do not try to instanciate this class, as it don't exist at runtime.
>
> `Result` does in fact exist in the namespace, but it's an empty `Rust` struct,
>
> and your type checker will warn you in any case because a `type Result = ...` is not supposed to be instanciable.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, Result
>
> def is_positive(x: int) -> Result[str, ValueError]:
>     if x > 0:
>         return Ok(f"Value is {x}")
>     msg = f"{x} is not positive"
>     return Err(ValueError(msg))
>
> def handle_variant(x: Result[str, ValueError]) -> str:
>     match x:
>         case Ok(value):
>             return f"Success: {value}"
>         case Err(error):
>             return f"Failure: {error}"
>
> res1 = is_positive(5).map(lambda s: s.upper()).pipe(handle_variant)
> assert res1 == "Success: VALUE IS 5"
>
> res2 = is_positive(-3).map(lambda s: s.upper()).pipe(handle_variant)
> assert res2 == "Failure: -3 is not positive"
> ```

Methods:

| Name | Description |
| --- | --- |
| `__eq__` | Checks equality between two `Result` instances. |
| `__ne__` | Checks inequality between two `Result` instances. |
| `swap` | Swaps the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") variants. |
| `flatten` | Flattens a nested `Result`. |
| `iter` | Returns an `Iterator` over the possibly contained value. |
| `map_star` | Maps a `Result[tuple[*U], E1]` to `Result[R, E1]` by unpacking the tuple. |
| `and_then_star` | Calls a function if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), unpacking the tuple. |
| `is_ok` | Returns `True` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |
| `is_err` | Returns `True` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |
| `unwrap` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `unwrap_err` | Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `map_or_else` | Maps a `Result[T, E]` to `U`. |
| `expect` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `expect_err` | Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `unwrap_or` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or a provided default. |
| `unwrap_or_else` | Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or computes it from a function. |
| `map` | Maps a `Result[T, E]` to `Result[U, E]`. |
| `map_err` | Maps a `Result[T, E]` to `Result[T, R]`. |
| `inspect` | Applies a function to the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, returning the original `Result`. |
| `inspect_err` | Applies a function to the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, returning the original `Result`. |
| `and_` | Returns `res` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value. |
| `and_then` | Calls `fn` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value of `self`. |
| `or_else` | Calls a function if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value. |
| `ok` | Converts from `Result[T, E]` to [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). |
| `err` | Converts from `Result[T, E]` to [`Option[E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). |
| `is_ok_and` | Returns True if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and the predicate is true for the contained value. |
| `is_err_and` | Returns True if the result is Err and the predicate is true for the error value. |
| `map_or` | Applies a function to the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value if present, otherwise returns the default value. |
| `transpose` | Transposes a Result containing an Option into an Option containing a Result. |
| `or_` | Returns res if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value of **self**. |

### `__eq__(other: object) -> bool`

Checks equality between two `Result` instances.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both are the same variant and their contained values are equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2) == Ok(2)
> assert Err("error") == Err("error")
> ```

### `__ne__(value: object) -> bool`

Checks inequality between two `Result` instances.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `object` | The other object to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both are not the same variant or their contained values are not equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2) != Err("error")
> assert Err("error") != Ok(2)
> assert Ok(2) != 2
> assert Err("error") != "error"
> ```

### `swap() -> Result[E, T]`

Swaps the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") variants.

Converts an `Ok[T]` into an `Err[T]` and an `Err[E]` into an `Ok[E]`.

Returns:

| Type | Description |
| --- | --- |
| `Result[E, T]` | The swapped result. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).swap().unwrap_err() == 2
> assert Err("error").swap().unwrap() == "error"
> ```

### `flatten[T1, E1]() -> Result[T1, E1]`

```
flatten[T1, E1]() -> Result[T1, E1]
```

```
flatten[T1, E1]() -> Err[T1, E1]
```

Flattens a nested `Result`.

Converts from `Result[Result[T1, E1], E1]` to `Result[T1, E1]`.

Equivalent to calling `Result.and_then(lambda x: x)`, but more convenient when there's no need to process the inner [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

Returns:

| Type | Description |
| --- | --- |
| `Result[T1, E1]` | The flattened result. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> a: Result[Result[str, int], int] = Ok(Ok("hello"))
> assert Ok("hello") == a.flatten()
> b: Result[Result[str, int], int] = Ok(Err(6))
> assert Err(6) == b.flatten()
> c: Result[Result[str, int], int] = Err(6)
> assert Err(6) == c.flatten()
> # flattening only remove one level of nesting at a time
> d: Result[Result[Result[str, int], int], int] = Ok(Ok(Ok("hello")))
> assert Ok(Ok("hello")) == d.flatten()
> assert Ok("hello") == d.flatten().flatten()
> ```

### `iter() -> PyoIterator[T]`

Returns an `Iterator` over the possibly contained value.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, or empty if [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(7).iter().next() == Some(7)
> assert Err("nothing!").iter().next().is_none()
> ```

### `map_star[*U, E1, R](func: Callable[[*U], R]) -> Result[R, E1]`

Maps a `Result[tuple[*U], E1]` to `Result[R, E1]` by unpacking the tuple.

Done by applying a function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value (which is expected to be a `tuple`).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], R]` | The function to apply to the unpacked `Ok` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1]` | A new `Result` with the mapped value if `Ok`, otherwise the original [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
> from operator import add
>
> assert Ok((2, 3)).map_star(add).unwrap() == 5
> assert Err("error").map_star(add).unwrap_err() == "error"
> ```

### `and_then_star[*U, E1, R](func: Callable[[*U], Result[R, E1]]) -> Result[R, E1]`

Calls a function if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), unpacking the tuple.

Done by applying a function to a contained `Ok` value (which is expected to be a tuple).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Result[R, E1]]` | The function to call with the unpacked `Ok` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1]` | The result of the function if `Ok`, otherwise the original [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> def to_str(x: int, y: int) -> Result[str, str]:
>     return Ok(f"{x},{y}")
>
> assert Ok((2, 3)).and_then_star(to_str).unwrap() == "2,3"
> assert Err("error").and_then_star(to_str).unwrap_err() == "error"
> ```

### `is_ok() -> bool`

Returns `True` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the result is an `Ok` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> x: Result[int, str] = Ok(2)
> assert x.is_ok()
>
> y: Result[int, str] = Err("Some error message")
> assert not y.is_ok()
> ```

### `is_err() -> bool`

Returns `True` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the result is an `Err` variant, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> x: Result[int, str] = Ok(2)
> assert not x.is_err()
>
> y: Result[int, str] = Err("Some error message")
> assert y.is_err()
> ```

### `unwrap() -> T`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

raises `ResultUnwrapError` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Ok` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, ResultUnwrapError
>
> assert Ok(2).unwrap() == 2
>
> try:
>     _ = Err(1).unwrap()
> except ResultUnwrapError as e:
>     assert str(e) == "called `unwrap` on an `Err`: 1"
> ```

### `unwrap_err() -> E`

Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

raises `ResultUnwrapError` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Returns:

| Type | Description |
| --- | --- |
| `E` | The contained `Err` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err
>
> assert Err("emergency failure").unwrap_err() == "emergency failure"
> ```
>
> ```
> from pyochain import Ok, ResultUnwrapError
>
> try:
>     _ = Ok(2).unwrap_err()
> except ResultUnwrapError as e:
>     assert str(e) == "called `unwrap_err` on Ok"
> ```

### `map_or_else[U](ok: Callable[[T], U], err: Callable[[E], U]) -> U`

Maps a `Result[T, E]` to `U`.

Done by applying a fallback function to a contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, or a default function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `ok` | `Callable[[T], U]` | The function to apply to the `Ok` value. | *required* |
| `err` | `Callable[[E], U]` | The function to apply to the `Err` value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `U` | The result of applying the appropriate function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> k = 21
> assert Ok("foo").map_or_else(len, lambda e: k * 2) == 3
> assert Err("bar").map_or_else(len, lambda e: k * 2) == 42
> ```

### `expect(msg: str) -> T`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

raises `ResultUnwrapError` with a provided message if the value is an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `Err`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The contained `Ok` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, ResultUnwrapError
>
> assert Ok(2).expect("No error") == 2
> try:
>     _ = Err(1).expect("Unexpected error")
> except ResultUnwrapError as e:
>     assert str(e) == "Unexpected error: 1"
> ```

### `expect_err(msg: str) -> E`

Returns the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

raises `ResultUnwrapError` with a provided message if the value is an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `msg` | `str` | The message to include in the exception if the result is `Ok`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `E` | The contained `Err` value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok, ResultUnwrapError
>
> e = Err("emergency failure").expect_err("Testing expect_err")
> assert str(e) == "emergency failure"
> try:
>     _ = Ok(10).expect_err("Testing expect_err")
> except ResultUnwrapError as e:
>     assert str(e) == "Testing expect_err: expected Err, got Ok(10)"
> ```

### `unwrap_or[D](default: D) -> T | D`

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or a provided default.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `D` | The value to return if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T \| D` | The contained `Ok` value or the provided default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).unwrap_or(10) == 2
> assert Err("error").unwrap_or(10) == 10
> ```

### `unwrap_or_else[**P, O](fn: Callable[Concatenate[E, P], O], *args: P.args, **kwargs: P.kwargs) -> T | O`

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T
```

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], O],
    *args: P.args,
    **kwargs: P.kwargs,
) -> O
```

```
unwrap_or_else[**P, O](
    fn: Callable[Concatenate[E, P], O],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T | O
```

Returns the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value or computes it from a function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], O]` | A function that takes the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value and returns a default value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `T \| O` | The contained `Ok` value or the result of the function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).unwrap_or_else(len) == 2
> assert Err("foo").unwrap_or_else(len) == 3
> ```

### `map[**P, R](fn: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> Result[R, E]`

Maps a `Result[T, E]` to `Result[U, E]`.

Done by applying a function to a contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, leaving an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T, P], R]` | The function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E]` | A new `Result` with the mapped value if `Ok`, otherwise the original `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map(lambda x: x * 2).unwrap() == 4
> assert Err("error").map(lambda x: x * 2).unwrap_err() == "error"
> ```

### `map_err[**P, R](fn: Callable[Concatenate[E, P], R], *args: P.args, **kwargs: P.kwargs) -> Result[T, R]`

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, R]
```

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, R]
```

```
map_err[**P, R](
    fn: Callable[Concatenate[E, P], R],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, R]
```

Maps a `Result[T, E]` to `Result[T, R]`.

Done by applying a function to a contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, leaving an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value untouched.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], R]` | The function to apply to the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, R]` | A new `Result` with the mapped error if `Err`, otherwise the original `Ok`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map_err(len).unwrap() == 2
> assert Err("foo").map_err(len).unwrap_err() == 3
> ```

### `inspect[**P](fn: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]`

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, E]
```

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, E]
```

```
inspect[**P](
    fn: Callable[Concatenate[T, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, E]
```

Applies a function to the contained [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, returning the original `Result`.

This is primarily useful for debugging or logging, allowing side effects to be performed on the `Ok` value without changing the result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T, P], object]` | Function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | The original result, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Vec
>
> seen = Vec[int](())
> assert Ok(2).inspect(lambda x: seen.append(x)).unwrap() == 2
> assert seen == Vec(2)
> ```

### `inspect_err[**P](fn: Callable[Concatenate[E, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]`

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, E]
```

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Err[T, E]
```

```
inspect_err[**P](
    fn: Callable[Concatenate[E, P], object],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, E]
```

Applies a function to the contained [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, returning the original `Result`.

This mirrors [`inspect`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.ResultType.inspect> "            inspect[**P](fn: Callable[Concatenate[T, P], object], *args: P.args, **kwargs: P.kwargs) -> Result[T, E]") but operates on the error value.

It is useful for logging or debugging error paths while keeping the `Result` unchanged.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], object]` | Function to apply to the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, E]` | The original result, unchanged. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Vec
>
> seen = Vec[str](())
> res = Err("oops").inspect_err(lambda e: seen.append(e)).unwrap_err()
> assert res == "oops"
> assert seen == Vec(["oops"])
> ```

### `and_[O, U](res: Result[U, O]) -> Result[U, E | O]`

```
and_[O, U](res: Result[U, O]) -> Result[U, O]
```

```
and_[O, U](res: Result[U, O]) -> Err[T, O]
```

Returns `res` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value.

This is often used for chaining operations that might fail.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `res` | `Result[U, O]` | The result to return if the original result is `Ok`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[U, E \| O]` | `res` if the original result is `Ok`, otherwise the original `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> x = Ok(2)
> y = Err("late error")
> assert x.and_(y).unwrap_err() == "late error"
>
> x = Err("early error")
> y = Ok("foo")
> assert x.and_(y).unwrap_err() == "early error"
>
> x = Err("not a 2")
> y = Err("late error")
> assert x.and_(y).unwrap_err() == "not a 2"
>
> x = Ok(2)
> y = Ok("different result type")
> assert x.and_(y).unwrap() == "different result type"
> ```

### `and_then[**P, T1, E1, E2, R](fn: Callable[Concatenate[T1, P], Result[R, E2]] | type[ResultType[Any, Any]], *args: P.args, **kwargs: P.kwargs) -> Result[R, E1 | E2]`

```
and_then[T1, E1](
    fn: type[ResultType[Any, Any]],
) -> Result[T1, E1]
```

```
and_then[**P, T1, E1, E2, R](
    fn: Callable[Concatenate[T1, P], Result[R, E2]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[R, E1 | E2]
```

Calls `fn` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"), otherwise returns the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value of `self`.

This function can be used for control flow based on `Result` values.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[T1, P], Result[R, E2]] \| type[ResultType[Any, Any]]` | The function to call with the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[R, E1 \| E2]` | The result of calling `fn` if the original result is `Ok`, otherwise the original `Err`. |

Examples:

```
from pyochain import Ok, Err, Result

def try_mul_to_str(x: int) -> Result[str, str]:
    if x < 100_000:
        return Ok(str(x * x))
    else:
        return Err("overflow")

assert Ok(2).and_then(try_mul_to_str) == Ok("4")
assert Ok(1_000_000).and_then(try_mul_to_str) == Err("overflow")
assert Err("hi").and_then(try_mul_to_str) == Err("hi")
```

Often used to chain fallible operations that may return `Err`.

```
from pyochain import Option, Some, NONE
from pathlib import Path

CONFIG = Path("pyproject")

def run(value: int = 10, path: Option[str] = NONE) -> Result[float, str]:
    return (
        check_toml(path.map(Path).unwrap_or(CONFIG))
        .map(lambda _: value)
        .and_then(parse_int)
        .and_then(reciprocal)
    )

def check_toml(path: Path) -> Result[None, str]:
    p = path.with_suffix(".toml")
    if p.exists():
        return Ok(None)
    else:
        return Err(f"File {p} does not exist")

def parse_int(s: str) -> Result[int, str]:
    try:
        return Ok(int(s))
    except ValueError:
        return Err(f"'{s}' is not a valid int")

def reciprocal(x: int) -> Result[float, str]:
    if x == 0:
        return Err("division by zero")
    else:
        return Ok(1 / x)

assert run() == Ok(0.1)
assert run(path=Some("ruff")) == Ok(0.1)
assert run(path=Some("bad")) == Err("File bad.toml does not exist")
assert run(value=0) == Err("division by zero")
assert run(value="hi") == Err("'hi' is not a valid int")
```

### `or_else[**P, R](fn: Callable[Concatenate[E, P], Result[object, R]], *args: P.args, **kwargs: P.kwargs) -> Result[T, R]`

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Ok[T, R]
```

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[object, R]
```

```
or_else[**P, R](
    fn: Callable[Concatenate[E, P], Result[object, R]],
    *args: P.args,
    **kwargs: P.kwargs,
) -> Result[T, R]
```

Calls a function if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value.

This is often used for handling errors by trying an alternative operation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `fn` | `Callable[Concatenate[E, P], Result[object, R]]` | The function to call with the `Err` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to fn. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to fn. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `Result[T, R]` | The original `Ok` value, or the result of the function if `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result
>
> def fallback(e: str) -> Result[int, str]:
>     return Ok(len(e))
>
> assert Ok(2).or_else(fallback).unwrap() == 2
> assert Err("foo").or_else(fallback).unwrap() == 3
> ```

### `ok() -> Option[T]`

```
ok() -> Some[T]
```

```
ok() -> Null[T]
```

Converts from `Result[T, E]` to [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

`Ok(v)` becomes `Some(v)`, and `Err(e)` becomes `None`.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | An `Option` containing the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value, or `None` if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(2).ok().unwrap() == 2
> assert Err("error").ok().is_none()
> ```

### `err() -> Option[E]`

```
err() -> Null[E]
```

```
err() -> Some[E]
```

Converts from `Result[T, E]` to [`Option[E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

`Err(e)` becomes `Some(e)`, and `Ok(v)` becomes `None`.

Returns:

| Type | Description |
| --- | --- |
| `Option[E]` | An `Option` containing the [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err") value, or `None` if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some
>
> assert Ok(2).err().is_none()
> assert Err("error").err().unwrap() == "error"
> ```

### `is_ok_and[**P](pred: Callable[Concatenate[T, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns True if the result is [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") and the predicate is true for the contained value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `pred` | `Callable[Concatenate[T, P], bool]` | Predicate function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to pred. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to pred. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if `Ok` and pred(value) is true, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).is_ok_and(lambda x: x > 1)
> assert not Ok(0).is_ok_and(lambda x: x > 1)
> assert not Err("err").is_ok_and(lambda x: x > 1)
> ```

### `is_err_and[**P](pred: Callable[Concatenate[E, P], bool], *args: P.args, **kwargs: P.kwargs) -> bool`

Returns True if the result is Err and the predicate is true for the error value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `pred` | `Callable[Concatenate[E, P], bool]` | Predicate function to apply to the Err value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to pred. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to pred. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if Err and pred(error) is true, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Err, Ok
>
> assert Err("foo").is_err_and(lambda e: len(e) == 3)
> assert not Err("bar").is_err_and(lambda e: e == "baz")
> assert not Ok(2).is_err_and(lambda e: True)
> ```

### `map_or[**P, R](default: R, f: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Applies a function to the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value if present, otherwise returns the default value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `default` | `R` | Value to return if the result is Err. | *required* |
| `f` | `Callable[Concatenate[T, P], R]` | Function to apply to the `Ok` value. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to f. | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to f. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | Result of f(value) if Ok, otherwise default. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).map_or(10, lambda x: x * 2) == 4
> assert Err("err").map_or(10, lambda x: x * 2) == 10
> ```

### `transpose[S]() -> Option[Result[S, E]]`

Transposes a Result containing an Option into an Option containing a Result.

Can only be called if the inner type is [`Option[S, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]").

The mapping is as follows:

- `Ok(Some(v))` becomes `Some(Ok(v))`
- `Ok(NONE)` becomes [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ")
- `Err(e)` becomes `Some(Err(e))`

Returns:

| Type | Description |
| --- | --- |
| `Option[Result[S, E]]` | Option containing a Result or NONE. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Some, NONE
>
> assert Ok(Some(2)).transpose().unwrap().unwrap() == 2
> assert Ok(NONE).transpose().is_none()
> assert Err("err").transpose().unwrap().unwrap_err() == "err"
> ```

### `or_[S, F](res: Result[S, F]) -> Result[T | S, F]`

```
or_[S, F](res: Result[S, F]) -> Ok[T, F]
```

```
or_[S, F](res: Result[S, F]) -> Result[S, F]
```

Returns res if the result is [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), otherwise returns the [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok") value of **self**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `res` | `Result[S, F]` | The result to return if the original result is `Err`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[T \| S, F]` | The original `Ok` value, or `res` if the original result is `Err`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err
>
> assert Ok(2).or_(Err("late error")).unwrap() == 2
> assert Err("early error").or_(Ok(2)).unwrap() == 2
> assert Err("not a 2").or_(Err("late error")).unwrap_err() == "late error"
> assert Ok(2).or_(Ok(100)).unwrap() == 2
> ```

## `ResultUnwrapError`

Bases: `RuntimeError`

```

              flowchart TD
              pyochain.core.ResultUnwrapError[ResultUnwrapError]

              

              click pyochain.core.ResultUnwrapError href "" "pyochain.core.ResultUnwrapError"
            
```

Raised when calling `unwrap` or `expect` on an [`Err`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Err> "            Err"), or `unwrap_err` or `expect_err` on an [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_result/index.md#pyochain.core._result.Ok> "            Ok").

## `Seq`

Bases: `PyoSequence[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core.Seq[Seq]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.core.Seq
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.core.Seq
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core.Seq href "" "pyochain.core.Seq"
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

Implements the `Sequence` Protocol from `collections.abc`, as well as [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence").

The underlying data structure is an immutable `tuple`, hence the memory efficiency is better than a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec> "            Vec").

Class Type Parameters:

<table>       <thead>         <tr>           <th>Name</th>           <th>Bound or Constraints</th>           <th>Description</th>           <th>Default</th>         </tr>       </thead>       <tbody>           <tr class="doc-section-item">             <td> <h3 class="doc doc-heading doc-heading-type_parameter" id="pyochain.core.Seq[T]">                  <code>T</code> </h3>            </td>             <td>             </td>             <td>               <div class="doc-md-description">                 <p>The type of the individual elements in the <code>Seq</code>.</p>               </div>             </td>             <td>                 <em>required</em>             </td>           </tr>       </tbody>     </table>

> [!TIP]
>
> `Seq(tuple)` is preferred over `Seq(list)` as this is a no-copy operation (Python optimizes `tuple` creation from another `tuple`).
>
> If you have an existing `list`, consider using [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec> "            Vec") instead to avoid unnecessary copying.
>
> If you need immediate iteration anyway, you can directly use [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_iterators/index.md#pyochain.core._iterators.Iter> "            Iter") instead.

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
> from pyochain import Seq
>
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
> from pyochain import Seq, Err, Ok
>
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
> from pyochain import Seq
>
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
> from pyochain import Seq
>
> s1 = Seq(1, 2, 3)
> s2 = (4, 5, 6)  # Can also concatenate a standard tuple
> s3 = s1.concat(s2)
> assert s3 == Seq(1, 2, 3, 4, 5, 6)
> ```

## `Set`

Bases: `PyoSet[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core.Set[Set]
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

                              pyochain.abc._set.PyoSet --> pyochain.core.Set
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
                



                pyochain.constructors.ArgsWrapper --> pyochain.core.Set
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core.Set href "" "pyochain.core.Set"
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
> from pyochain import Set, Iter, Range
>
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
> b = Iter(fs).find(find_one).unwrap()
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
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
> from pyochain import Set
>
> s1 = Set(1, 2, 3)
> s2 = Set(1, 2)
> assert s1 > s2
> assert not s2 > s1
> ```

### `isdisjoint(s: Iterable[object]) -> bool`

Return True if two sets have a null intersection.

## `SetMut`

Bases: `PyoMutableSet[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core.SetMut[SetMut]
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

                              pyochain.abc._mutable_set.PyoMutableSet --> pyochain.core.SetMut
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.core.SetMut
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core.SetMut href "" "pyochain.core.SetMut"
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

Unlike [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_set/index.md#pyochain.core._set.Set> "            Set") which is immutable, `SetMut` allows in-place modification of elements.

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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut
>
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
> from pyochain import SetMut, Vec
>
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
> from pyochain import SetMut
>
> s = SetMut("a", "b")
> s_copy = s.copy()
> s_copy.add("c")
> assert not "c" in s
> assert "c" in s_copy
> ```

### `discard(value: T) -> None`

Remove an element from **self** if it is a member.

Unlike [`SetMut::remove`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_set/index.md#pyochain.core._set.SetMut.remove> "            remove(element: T) -> None"), this method does not raise an exception when an element is missing from the set.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The element to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut, Vec
>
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

## `SliceView`

Bases: `PyoSequence[T]`

```

              flowchart TD
              pyochain.core.SliceView[SliceView]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.core.SliceView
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
                





              click pyochain.core.SliceView href "" "pyochain.core.SliceView"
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

A zero-copy, composable slice view over any `collections::abc::Sequence`.

A `SliceView` presents a live window into an existing sequence:

- reads and writes reflect the underlying sequence
- view-to-view slicing composes in O(1)
- no data is copied unless explicitly requested.

Any object that implements `__len__` and `__getitem__` with integer indices is accepted

**Credits**

- Original code and idea by @julianofischer in https://github.com/julianofischer/sliceview
- Generically typed version by @hwelch-fle in https://github.com/hwelch-fle/sliceview which is what was used as the basis for this implementation.

No major changes besides linter/type-checker/docstring related-changes were made, besides the name (titled `SliceView` here instead of `sliceview` in the original repos).

And of course the pyochain integration with [`PyoSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSequence> "            PyoSequence").

Examples:

```
from pyochain import SliceView, Seq

sv = SliceView([0, 1, 2, 3, 4, 5])
assert sv[1:4].iter().collect(Seq) == Seq(1, 2, 3)
assert sv[::2].iter().collect(Seq) == Seq(0, 2, 4)

sv2 = sv[1:][::2]  # composed — O(1), no copy
assert sv2.iter().collect(Seq) == Seq(1, 3, 5)
```

Methods:

| Name | Description |
| --- | --- |
| `__new__` | Create a new `SliceView` over the given sequence. |
| `advance` | Shift the view's window forward by *n* index positions in-place. |

Attributes:

| Name | Type | Description |
| --- | --- | --- |
| `inner` | `Final[Sequence[T] \| MutableSequence[T]]` | Final\[Sequence\[T\] \| MutableSequence\[T\]\]: The underlying sequence that this view is based on. |

### `inner: Final[Sequence[T] | MutableSequence[T]]`

Final\[Sequence\[T\] | MutableSequence\[T\]\]: The underlying sequence that this view is based on.

### `__new__(base: Sequence[T], start: slice | int | None = None, stop: int | None = None, step: int | None = None) -> Self`

```
__new__(base: Sequence[T]) -> Self
```

```
__new__(base: Sequence[T], start: slice) -> Self
```

```
__new__(
    base: Sequence[T],
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> Self
```

Create a new `SliceView` over the given sequence.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `base` | `Sequence[T]` | The underlying sequence. | *required* |
| `start` | `slice \| int \| None` | Starting index of the view (inclusive). Defaults to 0. | `None` |
| `stop` | `int \| None` | Ending index of the view (exclusive). Has no effect if **start** is a `slice`. | `None` |
| `step` | `int \| None` | Step size for the view. Has no effect if **start** is a `slice`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `Self` | A new `SliceView` instance. |

### `advance(n: int) -> Self`

Shift the view's window forward by *n* index positions in-place.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Positions to advance (negative to retreat). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Self` | the view with its window advanced. |

Examples:

This can be useful for sliding windows:

```
from pyochain import SliceView, Range, Seq

data = Range(10).iter().collect(Seq)
sv = SliceView(data, 0, 3)
assert sv.iter().collect(Seq) == Seq(0, 1, 2)

sv.advance(3)
assert sv.iter().collect(Seq) == Seq(3, 4, 5)
```

## `Vec`

Bases: `PyoMutableSequence[T]`, `ArgsWrapper[T]`

```

              flowchart TD
              pyochain.core.Vec[Vec]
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

                              pyochain.abc._sequences.PyoMutableSequence --> pyochain.core.Vec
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
                




                pyochain.constructors.ArgsWrapper --> pyochain.core.Vec
                                pyochain.constructors.FromArgs --> pyochain.constructors.ArgsWrapper
                                pyochain.constructors.FromIter --> pyochain.constructors.FromArgs
                

                pyochain.constructors.Wrapper --> pyochain.constructors.ArgsWrapper
                



              click pyochain.core.Vec href "" "pyochain.core.Vec"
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

Implement `collections::abc::MutableSequence`, and pyochain's [`PyoMutableSequence`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoMutableSequence> "            PyoMutableSequence") ABC.

Unlike [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_seq/index.md#pyochain.core._seq.Seq> "            Seq") which is immutable, `Vec` allows in-place modification of elements.

As such, `Vec` is more suitable when you need to build up a collection incrementally, or when you need to perform many modifications on the collection.

On the other hand, [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_seq/index.md#pyochain.core._seq.Seq> "            Seq") is more memory efficient when you have a fixed collection that doesn't require modification.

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
> from pyochain import Vec
>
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
> from pyochain import Vec
>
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

[`Vec::repeat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.repeat_mut> "            repeat_mut(n: int) -> Self") which modifies the `Vec` in place.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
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

[`Vec::repeat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.repeat> "            repeat(n: int) -> Vec[T]") which returns a new `Vec` (copy).

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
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
> from pyochain import Vec
>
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
> from pyochain import Vec, Iter
>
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
> from pyochain import Vec, Iter
>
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

[`Vec::concat_mut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.concat_mut> "            concat_mut(other: IntoVec[T]) -> Self") which modifies **self** in place.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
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

- [`concat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_vec/index.md#pyochain.core._vec.Vec.concat> "            concat(other: IntoVec[T]) -> Vec[T]") which returns a new `Vec` (copy).
- [`extend`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoMutableSequence.extend> "            extend(values: Iterable[T]) -> None") which can take any `Iterable`.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v1 = Vec(1, 2, 3)
> v2 = [4, 5, 6]  # Can also concatenate a standard list
> expected = Vec(1, 2, 3, 4, 5, 6)
> assert v1.concat_mut(v2) == expected
> assert v1 == expected
> ```

## `option[T](value: T | None) -> Option[T]`

Creates an [`Option[V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.Option> "            Option[T] = Some[T] | Null[T]") from a value that may be `None`.

When calling `Option(value)`, this method automatically redirects to: - `Some(value)` if the value is not `None` - [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the value is `None`

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T \| None` | The value to convert into an `Option[T]`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the value is not `None`, otherwise `NONE`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import option, Some, NONE
>
> assert option(42) == Some(42)
> assert option(None).is_none()
> ```

## `then_if_some[T](value: T) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") based on the truthiness of a value.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the value is truthy, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import then_if_some, Some
>
> assert then_if_some(42) == Some(42)
> assert then_if_some(0).is_none()
> assert then_if_some("hello") == Some("hello")
> assert then_if_some("").is_none()
> assert then_if_some(()).is_none()  # Empty sequence is falsy
> ```

## `then_if_true[T](value: T, *, predicate: Callable[[T], bool]) -> Option[T]`

Creates an [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") based on a **predicate** condition on the provided **value**.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to wrap in [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some") if the condition is `True`. | *required* |
| `predicate` | `Callable[[T], bool]` | The condition to evaluate. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(value)` if the condition is `True`, otherwise [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/_option/index.md#pyochain.core._option.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   "). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import then_if_true, Some
>
> assert then_if_true(42, predicate=lambda x: x == 42) == Some(42)
> assert then_if_true(21, predicate=lambda x: x == 42).is_none()
>
> from pathlib import Path
>
> readme_path = then_if_true(Path("README.md"), predicate=Path.exists).map(str)
> assert readme_path == Some("README.md")
> ```
