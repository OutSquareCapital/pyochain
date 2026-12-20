# `pyochain.abc`

ABCs provided by pyochain.

The ABCs in this module are designed to replicate the `collections::abc` builtin library, with additional methods provided by pyochain.

Each ABC is prefixed by `Pyo` to avoid name conflicts with the builtin ABCs.

They have 3 purposes:

1. Provide a common interface and DRY implementation for pyochain concrete classes.
2. A type hierarchy for static type checking, duck typing, isinstance checks, and flexibility in function signatures.
3. Custom subclassing for users who want to implement their own collection/iterable types.

> [!WARNING]
>
> Unlike the builtin ABCs, no `__subclasshook__` is implemented, meaning that `isinstance` and `issubclass` checks will only return `True` for classes that explicitly inherit from the ABCs, or are registered with the ABCs via `ABCMeta.register`.
>
> Additionally, missing abstract methods won't raise `TypeError` on instantiation.
>
> Hence, rely on type checkers and static analysis tools to catch missing methods, rather than runtime checks.

Classes:

| Name | Description |
| --- | --- |
| `PyoCollection` | Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Collection[T]`. |
| `PyoContainer` | ABC for `collections.abc.Container` Protocol. |
| `PyoSized` | ABC for `collections.abc.Sized` Protocol. |
| `PyoIterable` | Base ABC for all pyochain `Iterables`. |
| `PyoIterator` | Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Iterator[T]`. |
| `PyoMapping` | Extends [`PyoCollection[K]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Mapping[K, V]`. |
| `PyoMutableMapping` | Extends [`PyoMapping[K, V]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping> "            PyoMapping") and `collections.abc.MutableMapping[K, V]`. |
| `PyoMutableSet` | Extends [`PyoSet[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSet> "            PyoSet") and `collections.abc.MutableSet[T]`. |
| `DoubleEndedIterator` | An `Iterator` that can be reversed. |
| `PyoMutableSequence` | Extends [`PyoSequence[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoSequence> "            PyoSequence") and `collections.abc.MutableSequence[T]`. |
| `PyoReversible` | Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Reversible[T]`. |
| `PyoSequence` | Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Sequence[T]`. |
| `PyoSet` | Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Set[T]`. |
| `PyoItemsView` | A view of the items (key-value pairs) in a pyochain mapping. |
| `PyoKeysView` | A view of the keys in a pyochain mapping. |
| `PyoMappingView` | Extends both `MappingView` from `collections.abc` and [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection"). |
| `PyoValuesView` | A view of the values in a pyochain mapping. |

## `PyoCollection`

Bases: `PyoIterable[T]`, `PyoContainer[Any]`, `PyoSized`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterable.PyoIterable --> pyochain.abc.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



              click pyochain.abc.PyoCollection href "" "pyochain.abc.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Collection[T]`.

This includes [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Seq> "            Seq"), [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Set> "            Set"), [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.SetMut> "            SetMut"), [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict"), etc...

Any concrete subclass must implement the required `Collection` dunder methods:

- `__iter__`
- `__len__`
- `__contains__`

## `PyoContainer`

Bases: `Checkable`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoContainer[PyoContainer]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.mixins.Checkable --> pyochain.abc.PyoContainer
                


              click pyochain.abc.PyoContainer href "" "pyochain.abc.PyoContainer"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

ABC for `collections.abc.Container` Protocol.

Methods:

| Name | Description |
| --- | --- |
| `contains` | Check if the `Container` contains the specified *value*. |

### `contains(value: T) -> bool`

Check if the `Container` contains the specified *value*.

This is equivalent to `value in self`, but as a method.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `T` | The value to check for existence. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if the value exists in the Collection, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> data = Dict(a=1, b=2)
>
> assert data.contains("a")
> assert not data.contains("c")
> ```

## `PyoSized`

Bases: `Checkable`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.mixins.Checkable --> pyochain.abc.PyoSized
                


              click pyochain.abc.PyoSized href "" "pyochain.abc.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

ABC for `collections.abc.Sized` Protocol.

Methods:

| Name | Description |
| --- | --- |
| `len` | Return the length of `Self`. |
| `is_empty` | Returns `True` if `Self` contains no elements. |

### `len() -> int`

Return the length of `Self`.

Equivalent to `len(self)`, but as a method.

Returns:

| Type | Description |
| --- | --- |
| `int` | The number of elements in `Self`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> assert Dict(a=1, b=2).len() == 2
> ```

### `is_empty() -> bool`

Returns `True` if `Self` contains no elements.

Equivalent to `len(self) == 0`, but as a method.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if `Self` is empty, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict
>
> d = Dict(())
> assert d.is_empty()
> d.insert(1, "a")
> assert not d.is_empty()
> ```

## `PyoIterable`

Bases: `Checkable`, `Fluent`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.mixins.Checkable --> pyochain.abc.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



              click pyochain.abc.PyoIterable href "" "pyochain.abc.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Base ABC for all pyochain `Iterables`.

It's the common API surface shared by:

- eager `Collections`: [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Seq> "            Seq"), [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Set> "            Set"), [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.SetMut> "            SetMut"), [`Dict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Dict> "            Dict")
- lazy `Iterator`: [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter")

It extends the standard `Iterable[T]` protocol, as well as [`Fluent`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Fluent> "            Fluent") and [`Checkable`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Checkable> "            Checkable").

All concrete subclasses must implement `__iter__()`.

> [!NOTE]
>
> The difference between an `Iterable` and an `Iterator` is often misunderstood, but it's actually quite simple.
>
> An `Iterable` is any object that can **create** an `Iterator`.
>
> It's sole responsbility is to provide an `__iter__` method.
>
> This method must return an object that have a `__next__` method, which is the actual `Iterator`.
>
> An `Iterator` is an object that can produce elements one at a time, and can be exhausted.
>
> When you do a `for x in my_iterable`, Python implicitly calls `my_iterable.__iter__(), and then repeatedly calls`next()`on the resulting`Iterator\` to get the elements.
>
> More concretely, a `list`, for example, is an `Iterable`.
>
> You can't call `next()` on a `list`, because it don't know how to produce elements by itself, it's primary responsibility being to **store** them.
>
> However, as soon as you call `map(my_list)`, `[x for x in my_list]`, (\*my\_list), or any other operation that needs to visit elements, an `Iterator` is created (implicitly or explicitly) from the `list`.
>
> It's also why `abc::Iterator::__iter__` returns `Self` by convention.

> [!NOTE]
>
> **Example**
>
> Since it's very straightforward to implement, it can very easily be integrated into business logic classes to provide them with a rich set of methods for free.
>
> ```
> from pyochain.abc import PyoIterable
> from dataclasses import dataclass
>
> @dataclass(slots=True)
> class ClientRegistry(PyoIterable[str]):
>     clients: list[str]
>
>     def __iter__(self):
>         return iter(self.clients)
>
> registry = ClientRegistry(["Alice", "Bob", "Charlie"])
>
> assert not registry.iter().all(lambda name: name.startswith("A"))
> assert registry.iter().join(", ") == "Alice, Bob, Charlie"
> assert registry.iter().map(str.lower).join(", ") == "alice, bob, charlie"
>
> x = (
>     registry
>     .ok_or("Registry is empty")
>     .map(lambda s: s.iter().join(", "))
>     .unwrap()
> )
> assert x == ("Alice, Bob, Charlie")
> ```

Methods:

| Name | Description |
| --- | --- |
| `iter` | Returns a [`PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator") object over `Self`. |

### `iter[I]() -> PyoIterator[I]`

Returns a [`PyoIterator`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterator> "            PyoIterator") object over `Self`.

By default, this returns an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter"), but can be overriden by concrete subclasses.

This method is the pyochain equivalent of the `__iter__` dunder method.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[I]` | An `Iterator` over the `Iterable`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> seq = Seq(1, 2, 3)
> iterator = seq.iter()
>
> assert iterator.collect(Seq) == Seq(1, 2, 3)
>
> # iterator is now empty
> assert iterator.collect(Seq).is_empty()
> assert iterator.next().is_none()
> ```

## `PyoIterator`

Bases: `PyoIterable[T]`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterable.PyoIterable --> pyochain.abc.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




              click pyochain.abc.PyoIterator href "" "pyochain.abc.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Iterator[T]`.

- An `Iterable` is any object capable of creating an `Iterator` (i.e., it implements the `__iter__()` method).
- An `Iterator` is an object representing a stream of data, generating the next value with each call to `__next__()`.

`Iterator`s are composable, meaning you can chain operations like [`map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]"), [`filter()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter> "            filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]"), etc., that will simply add a new step to the processing pipeline without executing it.

Thus, it can be considered akin to a SQL query: An `Iterator` represents a recipe for how to process the data.

Terminal operations (like [`collect()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.collect> "            collect[R](collector: Callable[[Iterator[T]], R]) -> R"), [`count()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.count> "            count() -> int"), [`all()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.all> "            all(predicate: Callable[[T], bool] | None = None) -> bool"), etc.) will "execute the query" by consuming the `Iterator` and producing a final result.

This is done by calling `__next__()` repeatedly until `StopIteration` is raised, which signals that the `Iterator` is exhausted.

Once this happened, the `Iterator` instance is empty and cannot be reused to produce new values.

A high-level way of thinking about how to use `Iterators` is to create one from a source of data, build a plan, and execute it.

Then, if the result is a new `Iterable`, you can create a new `Iterator` from it and repeat the process.

If all of this doesn't sound familiar, it's simply because Python does this in an implicit way.

A *for loop* will create an `Iterator` from the provided iterable, and consume it until exhaustion.

For example, a `list` knows its size, how to access items by index, etc..

But it does not know how to iterate over itself, i.e returns elements one by one and stop once x event happens.

It knows, however, how to create an `Iterator` object that will handle this.

All concrete subclasses must implement the required `Iterator` dunder methods:

- `__iter__`
- `__next__`

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some
> from pyochain.abc import PyoIterator
>
> class Count(PyoIterator[int]):
>     def __init__(self, start: int = 0):
>         self.current = start
>
>     def __iter__(self):
>         return self
>
>     def __next__(self):
>         val = self.current
>         self.current += 1
>         return val
>
> counter = Count(5)
> assert counter.next() == Some(5)
> assert counter.next() == Some(6)
> assert counter.iter().take(3).collect(Seq) == Seq(7, 8, 9)
> ```

Methods:

| Name | Description |
| --- | --- |
| `from_count` | Create an `Iterator` of evenly spaced values, beginning with *start*. |
| `from_fn` | Create an `Iterator` from a generator function. |
| `once` | Create an `Iterator` that yields a single value. |
| `once_with` | Create an `Iterator` that lazily generates a value exactly once by invoking the provided closure. |
| `repeat` | Repeat the provided object **n** times as elements of an `Iterator`. |
| `successors` | Create an iterator of successive values computed from the previous one. |
| `accumulate` | Return an `Iterator` of accumulated binary **function** results. |
| `all` | Tests if every element of the `Iterator` is truthy. |
| `all_equal` | Return `True` if all items of the `Iterator` are equal. |
| `all_unique` | Returns `True` if all the elements of the `Iterator` are unique. |
| `all_unique_by` | Returns True if all the elements of **self** transformed by **key** are unique. |
| `any` | Tests if any element of the `Iterator` is truthy. |
| `arg_max` | Index of the first occurrence of a maximum value in the `Iterator`. |
| `arg_max_by` | Index of the first occurrence of a maximum value in the `Iterator` based on a *key* function. |
| `arg_min` | Index of the first occurrence of a minimum value in the `Iterator`. |
| `arg_min_by` | Index of the first occurrence of a minimum value in the `Iterator` based on a *key* function. |
| `batched` | Batch elements into tuples of length n and return a new `Iterator`. |
| `chain` | Concatenate **self** with one or more `Iterables`, any of which may be infinite. |
| `collect` | Consume the `Iterator` into the *collector* type or function. |
| `collect_into` | Collects all the items from the `Iterator` into a `MutableSequence`. |
| `combinations` | Return an `Iterator` of `tuple` with **r** elements of type `T`. |
| `combinations_with_replacement` | Return r length subsequences of elements from the `Iterator`, allowing individual elements to be repeated more than once. |
| `compress` | Filter elements using a boolean selector iterable. |
| `count` | Consume the `Iterator` and return the number of elements it contained. |
| `cycle` | Yield elements from the `Iterator` endlessly, saving a copy of each call to `next()`. |
| `enumerate` | Return a `Iterator` of (index, value) pairs. |
| `eq` | Return `True` if **self** and *other* contain the same items in the same order. |
| `filter` | Creates an `Iterator` with an optional closure to determine if an element should be yielded. |
| `filter_false` | Return elements for which **func** predicate is `False`. |
| `filter_map` | Creates an iterator that both filters and maps. |
| `filter_map_star` | Creates an iterator that both filters and maps, where each element is an iterable. |
| `filter_star` | Creates an `Iterator` which uses a closure **func** to determine if an element should be yielded, where each element is an iterable. |
| `find` | Searches for an element of an iterator that satisfies a `predicate`. |
| `find_map` | Applies function to the elements of the `Iterator` and returns the first Some(R) result. |
| `flat_map` | Creates an `Iterator` that applies a function to each element of the original `Iterator` and flattens the result. |
| `flat_map_star` | Unpacks each element of the `Iterator` into positional arguments for the **func**, applies the function, and flattens the result. |
| `flatten` | Creates an `Iterator` that flattens nested structures. |
| `fold` | Fold every element of the `Iterator` into an accumulator by applying an operation, returning the final result. |
| `fold_star` | Fold every element of the `Iterator` into an accumulator by applying an operation, returning the final result. |
| `for_each` | Consume the `Iterator` by applying a function to each element in the `Iterable`. |
| `for_each_star` | Consume the `Iterator` by applying a function to each unpacked element in the `Iterable`. |
| `ge` | Return `True` if **self** is lexicographically greater than or equal to *other*. |
| `group_by` | Make an `Iterator` that returns consecutive keys and groups from the iterable. |
| `gt` | Return `True` if **self** is lexicographically strictly greater than *other*. |
| `intersperse` | Creates a new `Iterator` which places a copy of separator between adjacent items of the original iterator. |
| `is_sorted` | Returns `True` if the items of the `Iterator` are in sorted order. |
| `is_sorted_by` | Returns `True` if the items of the `Iterator` are in sorted order according to the key function. |
| `join` | Join all elements of the `Iterator` into a single `str`, with a specified separator. |
| `last` | Consume the `Iterator` and return it's last element. |
| `le` | Return `True` if **self** is lexicographically less than or equal to *other*. |
| `lt` | Return `True` if **self** is lexicographically strictly less than *other*. |
| `map` | Apply a function **func** to each element of the `Iterator`. |
| `map_juxt` | Apply several functions to each item of the `Iterator`. |
| `map_star` | Applies a function to each element.where each element is a `tuple`. |
| `map_while` | Creates an `Iterator` that both yields elements based on a predicate and maps. |
| `map_windows` | Calls the given *func* for each contiguous window of size *length* over `Self`. |
| `map_windows_star` | Similar to `map_windows`, but the provided function is called with each element of the window as separate arguments. |
| `map_with` | Applies a function to the elements of this `Iterator` and additional iterables. |
| `max` | Return the maximum element of the `Iterator`. |
| `max_by` | Return the maximum element of the `Iterator` using a custom **key** function. |
| `min` | Return the minimum of the `Iterator`. |
| `min_by` | Return the minimum element of the `Iterator` using a custom **key** function. |
| `ne` | Return `True` if **self** and *other* differ in value or length. |
| `next` | Return the next element in the `Iterator`. |
| `nth` | Return the nth item of the `Iterable` at the specified *n*. |
| `pairwise` | Return successive overlapping pairs from the `Iterator`. |
| `partition` | Consumes the `Iterator`, creating two [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") from it. |
| `peekable` | Creates an iterator which can use the peek and peek\_mut methods to look at the next element of the `Iterator` without consuming it. |
| `permutations` | Return successive *r* length permutations of elements from the `Iterator`. |
| `product` | Computes the Cartesian product with other `Iterable`. |
| `reduce` | Apply a function of two arguments cumulatively to the items of an iterable, from left to right. |
| `scan` | Transform elements by sharing state between iterations. |
| `skip` | Create an `Iterator` that skips the first n elements. |
| `skip_while` | Skip elements from the `Iterator` while the *predicate* is `True`. |
| `slice` | Make an `Iterator` that returns selected elements from the iterable. |
| `sort` | Sort the elements of the `Iterator`. |
| `sort_by` | Sort the elements of the sequence transformed by the key function. |
| `step_by` | Creates an `Iterator` starting at the same point, but stepping by the given **step** at each iteration. |
| `sum` | Return the sum of the `Iterator`. |
| `tail` | Return an `Iterator` of the last **n** elements of the `Iterator`. |
| `take` | Creates an iterator that yields the first n elements, or fewer if the underlying iterator ends sooner. |
| `take_while` | Yield elements from the `Iterator` as long as the predicate evaluates to `True`. |
| `tee` | Split `Self` into `n` new independants `Iterators`. |
| `try_collect` | Fallibly transforms **self** into a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), short circuiting if a failure is encountered. |
| `try_find` | Applies a function returning [`Result[bool, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]") to find first matching element. |
| `try_fold` | Folds every element into an accumulator, short-circuiting on error. |
| `try_for_each` | Applies a fallible function to each item in the `Iterator`, stopping at the first error and returning that error. |
| `try_reduce` | Reduces elements to a single one, short-circuiting on error. |
| `unique` | Return only unique elements of the `Iterator`. |
| `unique_by` | Return only unique elements of the iterable. |
| `unpack_into` | Unpack the `Iterator` in the provided *func*, and return the result. |
| `unzip` | Converts an `Iterator` of pairs into a pair of `Iterator`s. |
| `with_position` | Return an `Iterator` over (`Position`, `T`) tuples. |
| `zip` | Yields n-length tuples, where n is the number of iterables passed as positional arguments. |
| `zip_longest` | Make an `Iterator` that aggregates elements from each of `Self` and input `Iterable`s. |

### `from_count(start: int = 0, step: int = 1) -> PyoIterator[int]`

Create an `Iterator` of evenly spaced values, beginning with *start*.

Can be used with [`map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]") to generate consecutive data points or with [`zip()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]") to add sequence numbers.

> [!WARNING]
>
> The `Iterator` returned is **infinite**, meaning it will never stop yielding elements.
>
> Be sure to use [`take`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.take> "            take(n: int) -> PyoIterator[T]") or [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") to limit the number of items taken.
>
> Otherwise you could quickly run out of memory, if you try to collect it into a collection.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int` | Starting value of the `Iterator`. | `0` |
| `step` | `int` | Difference between consecutive values. | `1` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[int]` | An `Iterator` of integers starting from **start** and increasing by **step**. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> assert Iter.from_count(10, 2).take(3).collect(Seq) == Seq(10, 12, 14)
> assert Iter.from_count(-5, 5).take(4).collect(Seq) == Seq(-5, 0, 5, 10)
> assert Iter.from_count(0, -1).take(5).collect(Seq) == (0, -1, -2, -3, -4)
> x = Iter.from_count(0, 5).map(lambda x: x**2).take(4).collect(tuple)
> assert x == (0, 25, 100, 225)
> y = Iter.from_count(0, 5).zip([1, 2, 3]).collect(tuple)
> assert y == ((0, 1), (5, 2), (10, 3))
> ```

### `from_fn[**P, R](f: Callable[P, Option[R]], *args: P.args, **kwargs: P.kwargs) -> PyoIterator[R]`

Create an `Iterator` from a generator function.

The `Callable` must return:

- `Some(value)` to yield a value
- [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") to stop the iteration

You could consider this as a way to create an `Iterator` where the `__next__()` is the `__call__()` method.

As such, you can either provide lambdas, partials, closures, or pre-existing classes where `__call__()` is implemented, but a `__next__()` is not desired.

If you do have an `Iterator` class, simply pass it to the regular constructor, as this will be more efficient, ergonomic and idiomatic.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[P, Option[R]]` | `Callable` that returns the next item wrapped in [`Option`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). | *required* |
| `*args` | `P.args` | Positional arguments to pass to **f**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **f**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` yielding values produced by **f**. |

> [!NOTE]
>
> In Rust, this avoids defining a full struct and implementing `Iterator` for it when you have simple logic to generate values.
>
> This is implemented for "Rust API compliance", but in Python, generators comprehensions/functions with `yield` statements are the ergonomic equivalent.

> [!NOTE]
>
> **Example**
>
> Closure with captured local variable:
>
> ```
> from pyochain import Iter, Some, NONE, Option
>
> def make_counter(max_val: int):
>     counter = 0
>
>     def gen() -> Option[int]:
>         nonlocal counter
>         counter += 1
>         return Some(counter) if counter <= max_val else NONE
>
>     return gen
>
> x = Iter.from_fn(make_counter(5)).collect(tuple)
> assert x == (1, 2, 3, 4, 5)
> ```
>
> Reading records from a text stream:
>
> ```
> from io import StringIO
>
> stream = StringIO("Alice\nBob\nCharlie\n")
>
> def read_name() -> Option[str]:
>     line = stream.readline()
>     return Some(line.rstrip("\n")) if line else NONE
>
> iterator = Iter.from_fn(read_name)
> assert iterator.next() == Some("Alice")
> assert iterator.next() == Some("Bob")
> assert iterator.next() == Some("Charlie")
> assert iterator.next().is_none()
> ```

### `once[V](value: V) -> PyoIterator[V]`

Create an `Iterator` that yields a single value.

It's a bit more performant compared to `Iter(value)`, since this bypass the runtime checks in its constructor.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `value` | `V` | The single value to yield. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[V]` | An `Iterator` yielding the specified value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> assert Iter.once(42).collect(Seq) == Seq(42)
> ```

### `once_with[**P, R](func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> PyoIterator[R]`

Create an `Iterator` that lazily generates a value exactly once by invoking the provided closure.

This is the lazy equivalent of [`once`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.once> "            once[V](value: V) -> PyoIterator[V]           classmethod   "), and can be useful if the value is expensive to compute and you want to defer its computation until the `Iterator` is consumed.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[P, R]` | The single value to yield. | *required* |
| `*args` | `P.args` | Positional arguments to pass to **func**. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments to pass to **func**. | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` yielding the specified value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> assert Iter.once_with(lambda: 42).collect(Seq) == Seq(42)
> ```

### `repeat[O](obj: O, n: int | None = None) -> PyoIterator[O]`

Repeat the provided object **n** times as elements of an `Iterator`.

If **n** is `None`, this will create an infinite `Iterator`.

Be sure to use [`take`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.take> "            take(n: int) -> PyoIterator[T]") or [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") to limit the number of items taken.

> [!WARNING]
>
> Each repetition is a reference to the same object, not a copy.
>
> This means that if the object is mutable and you modify one of the repetitions, all next repetitions will reflect that change.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `obj` | `O` | The object to repeat. | *required* |
| `n` | `int \| None` | Optional number of repetitions. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[O]` | An `Iterator` of repeated **obj**. |

**See Also**

[`cycle`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.cycle> "            cycle() -> PyoIterator[T]") to repeat the **elements** of the `Iterator`.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Iter
>
> assert Iter.repeat(1, 3).collect(Seq) == (1, 1, 1)
> assert Iter.repeat(("a", "b"), 2).collect(Seq) == (("a", "b"), ("a", "b"))
> ```
>
> A common use for repeat is to supply a stream of constant values to map or zip:
>
> ```
> from pyochain import Range
>
> out = Range(10).iter().map_with(pow, Iter.repeat(2)).collect(Seq)
> assert out == (0, 1, 4, 9, 16, 25, 36, 49, 64, 81)
> ```
>
> Shared reference behavior:
>
> ```
> from pyochain import Vec
>
> base = ["Alice", "Bob", "Charlie"]
>
> first, second = Iter.repeat(base).take(2).collect(tuple)
> first.append("Joe")
>
> assert first == ["Alice", "Bob", "Charlie", "Joe"]
> assert base == ["Alice", "Bob", "Charlie", "Joe"]
> assert second == ["Alice", "Bob", "Charlie", "Joe"]
> assert first is second and first is base and second is base
> ```

### `successors[U](first: Option[U], succ: Callable[[U], Option[U]]) -> PyoIterator[U]`

Create an iterator of successive values computed from the previous one.

The iterator yields `first` (if it is [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some")), then repeatedly applies **succ** to the previous yielded value until it returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `first` | `Option[U]` | Initial item. | *required* |
| `succ` | `Callable[[U], Option[U]]` | Successor function. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[U]` | `Iterator` yielding `first` and its successors. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Some, NONE, Option, Seq
>
> def next_pow10(x: int) -> Option[int]:
>     return Some(x * 10) if x < 10_000 else NONE
>
> a = Iter.successors(Some(1), next_pow10).collect(Seq)
> assert a == (1, 10, 100, 1000, 10000)
> b = Iter.successors(NONE, next_pow10).collect(Seq)
> assert b == ()
> ```

### `accumulate[S](func: Callable[[S, S], S] | None = None, initial: S | None = None) -> PyoIterator[S]`

```
accumulate[S](
    func: None = None, initial: S | None = None
) -> PyoIterator[S]
```

```
accumulate[I, N](
    func: Callable[[I, N], I], initial: I | None = None
) -> PyoIterator[I]
```

Return an `Iterator` of accumulated binary **function** results.

In principle, `accumulate` is similar to [`fold`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.fold> "            fold[B](init: B, func: Callable[[B, T], B]) -> B") if you provide it with the same binary function.

However, instead of returning the final accumulated result, it returns an `Iterator` that yields the current value `T` of the accumulator for each iteration.

In other words, the last element yielded by `accumulate` is what would have been returned by [`fold`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.fold> "            fold[B](init: B, func: Callable[[B, T], B]) -> B") if it had been used instead.

**function** should accept two arguments, an accumulated total and a value from the `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[S, S], S] \| None` | Optional binary function to apply cumulatively. If `None`, the default is to use addition (`operator.add`). | `None` |
| `initial` | `S \| None` | Optional initial value to start the accumulation. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[S]` | A new `Iterator` with accumulated results. |

> [!NOTE]
>
> **Example**
>
> ```
> import operator as op
> from pyochain import Seq
>
> s = Seq(1, 2, 3)
> assert s.iter().accumulate().collect(tuple) == (1, 3, 6)
> assert s.iter().accumulate(initial=10).collect(tuple) == (10, 11, 13, 16)
> assert s.iter().accumulate(op.mul).collect(tuple) == (1, 2, 6)
> assert s.iter().accumulate(op.add, 0).collect(Seq) == (0, 1, 3, 6)
> # The final accumulated result is the same as fold:
> assert s.iter().fold(0, op.add) == 6
> assert s.iter().accumulate(op.mul).collect(Seq) == (1, 2, 6)
> assert s.iter().accumulate().collect(Seq) == (1, 3, 6)
> ```
>
> To compute a running minimum, set function to `min()`.
>
> For a running maximum, set function to `max()`.
>
> Or for a running product, set function to `operator.mul()`.
>
> To build an amortization table, accumulate the interest and apply payments:
>
> ```
> from pyochain import Iter
> import operator
>
> data = Seq(3, 4, 6, 2, 1, 9, 0, 7, 5, 8)
> running_max = data.iter().accumulate(max).collect(Seq)
> assert running_max == (3, 4, 6, 6, 6, 9, 9, 9, 9, 9)
>
> running_product = data.iter().accumulate(operator.mul).collect(Seq)
> assert running_product == (3, 12, 72, 144, 144, 1296, 0, 0, 0, 0)
>
> # Amortize a 5% loan of 1000 with 10 annual payments of 90
> update = lambda balance, payment: round(balance * 1.05) - payment
> res = Iter.repeat(90, 10).accumulate(update, initial=1_000).collect(list)
> assert res == [1000, 960, 918, 874, 828, 779, 728, 674, 618, 559, 497]
> ```

### `all(predicate: Callable[[T], bool] | None = None) -> bool`

Tests if every element of the `Iterator` is truthy.

`all` can optionally take a closure that returns true or false.

It applies this closure to each element of the `Iterator`, and if they all return true, then so does `all`.

If any of them return false, it returns false.

An empty `Iterator` returns true.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool] \| None` | Optional function to evaluate each item. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if all elements match the predicate, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, True).iter().all()
> assert Seq().iter().all()
> assert not Seq(1, 0).iter().all()
>
> def is_even(x: int) -> bool:
>     return x % 2 == 0
>
> assert Seq(2, 4, 6).iter().all(is_even)
> assert not Seq("a", "", "c").iter().all()
> assert not Seq(1, None, 3).iter().all()
> ```

### `all_equal[U](key: Callable[[T], U] | None = None) -> bool`

Return `True` if all items of the `Iterator` are equal.

A function that accepts a single argument and returns a transformed version of each input item can be specified with **key**.

Credits to **more-itertools** for the implementation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U] \| None` | Function to transform items before comparison. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all items are equal, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> assert Seq("AaaA").iter().all_equal(key=str.casefold)
> assert Range(9).iter().all_equal(key=lambda x: x < 10)
> assert not Range(9).iter().all_equal()
> ```

### `all_unique[U]() -> bool`

Returns `True` if all the elements of the `Iterator` are unique.

The function returns as soon as the first non-unique element is encountered.

Elements are assumed to be hashable.

If you need to check uniqueness based on a custom key function, use `PyoIterable::all_unique_by` instead.

> [!TIP]
>
> If you already have an existing `Collection`, you can alternatively check uniqueness by comparing the length of the collection to the length of a set created from it.
>
> On a "worst" case scenario (all elements are unique), this can be a bit faster on large (100k + items) collections, by around 1.15x (i.e 15% faster).
>
> Or on very small (10 items or less), where the overhead of creating the `Iterator` makes it 2x slower than simply creating the set.
>
> Altough, at this point, the operation is so fast that the difference is negligible, unless you are doing it in a hot loop.
>
> All things considered, `all_unique` early-exits on first duplicate can make it orders of magnitude faster, when your probability of duplicates is anything but very low.

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements are unique, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Set
>
> assert not Seq("ABCB").iter().all_unique()
> assert Seq("ABCb").iter().all_unique()
>
> # Alternative way to check uniqueness by comparing lengths:
> collection = Seq(1, 2, 3, 3)
> assert not collection.len() == collection.pipe(Set).len()
> ```

### `all_unique_by[U](key: Callable[[T], U]) -> bool`

Returns True if all the elements of **self** transformed by **key** are unique.

The function returns as soon as the first non-unique element is encountered.

Credits to **more-itertools** for the implementation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U]` | Function to transform items before comparison. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements are unique, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq("ABCb").iter().all_unique()
> assert not Seq("ABCb").iter().all_unique_by(str.lower)
> ```

### `any(predicate: Callable[[T], bool] | None = None) -> bool`

Tests if any element of the `Iterator` is truthy.

`any` can optionally take a closure that returns true or false.

It applies this closure to each element of the `Iterator`, and if any of them return true, then so does `any`.

If they all return false, it returns false.

An empty `Iterator` returns false.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool] \| None` | Optional function to evaluate each item. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | True if any element matches the predicate, False otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> assert Seq(0, 1).iter().any()
> assert not Range(0).iter().any()
>
> def is_even(x: int) -> bool:
>     return x % 2 == 0
>
> assert Seq(1, 3, 4).iter().any(is_even)
> ```

### `arg_max() -> int`

Index of the first occurrence of a maximum value in the `Iterator`.

Credits to more-itertools for the implementation.

Returns:

| Type | Description |
| --- | --- |
| `int` | The index of the maximum value. |

> [!NOTE]
>
> **Example**
>
> Basic usage:
>
> ```
> from pyochain import Iter, Seq
>
> assert Iter("abcdefghabcd").arg_max() == 7
> assert Iter(0, 1, 2, 3, 3, 2, 1, 0).arg_max() == 3
> ```
>
> Identify the best machine learning model:
>
> ```
> models = Seq("svm", "random forest", "knn", "naïve bayes")
> accuracy = Seq(68, 61, 84, 72)
>
> # Most accurate model
> assert models.get(accuracy.iter().arg_max()).unwrap() == "knn"
>
> # Best accuracy
> assert accuracy.iter().max() == 84
> ```

### `arg_max_by[U](key: Callable[[T], U]) -> int`

Index of the first occurrence of a maximum value in the `Iterator` based on a *key* function.

The *key* function must accept a single argument and return a transformed, comparable version of each input item.

Credits to more-itertools for the implementation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U]` | Function to determine the value for comparison. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | The index of the maximum value. |

> [!NOTE]
>
> **Example**
>
> Basic usage:
>
> ```
> from pyochain import Seq
>
> assert Seq("a", "bbb", "cc").iter().arg_max_by(len) == 1
> assert Seq("Alice", "bob", "charlie").iter().arg_max_by(str.lower) == 2
> ```
>
> Identify the best machine learning model:
>
> ```
> models = Seq("svm", "random forest", "knn", "naïve bayes")
> accuracy = Seq("68", "61", "84", "72")
>
> # Most accurate model
> assert models.get(accuracy.iter().arg_max_by(int)).unwrap() == "knn"
>
> # Best accuracy
> assert accuracy.iter().max_by(int) == "84"
> ```

### `arg_min() -> int`

Index of the first occurrence of a minimum value in the `Iterator`.

Credits to **more-itertools** for the examples.

Returns:

| Type | Description |
| --- | --- |
| `int` | The index of the minimum value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq("efghabcdijkl").iter().arg_min() == 4
> assert Seq(3, 2, 1, 0, 4, 2, 1, 0).iter().arg_min() == 3
> ```

### `arg_min_by[U](key: Callable[[T], U]) -> int`

Index of the first occurrence of a minimum value in the `Iterator` based on a *key* function.

The *key* function must accept a single argument and return a transformed, comparable version of each input item.

Credits to more-itertools for the implementation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U]` | Function to determine the value for comparison. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `int` | The index of the minimum value. |

> [!NOTE]
>
> **Example**
>
> Basic usage:
>
> ```
> from pyochain import Seq
>
> assert Seq("aaa", "b", "cc").iter().arg_min_by(len) == 1
> assert Seq("Alice", "bob", "Charlie").iter().arg_min_by(str.lower) == 0
> ```
>
> Find the fastest healing family member based on age:
>
> ```
> def cost(x: int) -> float:
>     "Days for a wound to heal given a subject's age."
>     return x**2 - 20 * x + 150
>
> labels = Seq("homer", "marge", "bart", "lisa", "maggie")
> ages = Seq(35, 30, 10, 9, 1)
> # Fastest healing family member
> assert labels.get(ages.iter().arg_min_by(cost)).unwrap() == "bart"
> # Age with fastest healing
> assert ages.iter().min_by(key=cost) == 10
> ```

### `batched(n: int, *, strict: bool = False) -> PyoIterator[tuple[T, ...]]`

```
batched(
    n: Literal[1], *, strict: Literal[True]
) -> PyoIterator[tuple[T]]
```

```
batched(
    n: Literal[2], *, strict: Literal[True]
) -> PyoIterator[tuple[T, T]]
```

```
batched(
    n: Literal[3], *, strict: Literal[True]
) -> PyoIterator[tuple[T, T, T]]
```

```
batched(
    n: Literal[4], *, strict: Literal[True]
) -> PyoIterator[tuple[T, T, T, T]]
```

```
batched(
    n: Literal[5], *, strict: Literal[True]
) -> PyoIterator[tuple[T, T, T, T, T]]
```

```
batched(
    n: int, *, strict: Literal[False]
) -> PyoIterator[tuple[T, ...]]
```

```
batched(
    n: int, *, strict: bool = False
) -> PyoIterator[tuple[T, ...]]
```

Batch elements into tuples of length n and return a new `Iterator`.

- The last batch may be shorter than n.
- The data is consumed lazily, just enough to fill a batch.
- The result is yielded as soon as a batch is full or when the `Iterator` is exhausted.

> [!NOTE]
>
> This is the closest equivalent to `Iterator::array_chunks` in Rust.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Number of elements in each batch. | *required* |
| `strict` | `bool` | If `True`, raises a ValueError if the last batch is not of length n. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[T, ...]]` | An iterable of batched tuples. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> a = Seq("ABCDEFG").iter().batched(3).collect(Seq)
> b = (("A", "B", "C"), ("D", "E", "F"), ("G",))
> assert a == b
> data = Seq(1, 1, 2, -2, 6, 0, 3, 1, 0)
> #           ^-----^  ^------^  ^-----^
> assert data.iter().batched(3, strict=True).map(sum).all(lambda x: x == 4)
> ```
>
> You can use it to group elements into fixed-size groups.
>
> ```
> from pyochain import Vec
>
> flattened_data = Vec("roses", "red", "violets", "blue", "sugar", "sweet")
> unflattened = flattened_data.iter().batched(2).collect(Vec)
> assert unflattened == [
>     ("roses", "red"),
>     ("violets", "blue"),
>     ("sugar", "sweet"),
> ]
> ```

### `chain[S, O](*others: Iterable[O]) -> PyoIterator[S | O]`

```
chain[S, O1](o1: Iterable[O1]) -> PyoIterator[S | O1]
```

```
chain[S, O1, O2](
    o1: Iterable[O1], o2: Iterable[O2]
) -> PyoIterator[S | O1 | O2]
```

```
chain[S, O1, O2, O3](
    o1: Iterable[O1], o2: Iterable[O2], o3: Iterable[O3]
) -> PyoIterator[S | O1 | O2 | O3]
```

```
chain[S, O1, O2, O3, O4](
    o1: Iterable[O1],
    o2: Iterable[O2],
    o3: Iterable[O3],
    o4: Iterable[O4],
) -> PyoIterator[S | O1 | O2 | O3 | O4]
```

```
chain[S, O1, O2, O3, O4, O5](
    o1: Iterable[O1],
    o2: Iterable[O2],
    o3: Iterable[O3],
    o4: Iterable[O4],
    o5: Iterable[O5],
) -> PyoIterator[S | O1 | O2 | O3 | O4 | O5]
```

Concatenate **self** with one or more `Iterables`, any of which may be infinite.

In other words, it links **self** and **others** together, in a chain. 🔗

An infinite `Iterable` will prevent the rest of the arguments from being included.

This is equivalent to `list.extend()`, except it is fully lazy and works with any `Iterable`.

> [!TIP]
>
> You can use [`Iter.once()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.once> "            once[V](value: V) -> PyoIterator[V]           classmethod   ") with `chain()` for lazily prepending values to an already existing `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*others` | `Iterable[O]` | Other iterables to concatenate. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[S \| O]` | A new `Iterator` which will first iterate over values from the original `Iterator` and then over values from the **others** `Iterable`s. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Iter, Range
>
> data = Seq(1, 2)
> # Multiple iterables of different types can be chained together:
> mixed = data.iter().chain((3, 4), [True], "hi").collect(Seq)
> assert mixed == (1, 2, 3, 4, True, "h", "i")
> # You can also chain infinite iterators,
> chained = (
>     data
>     .iter()
>     .chain(Iter.from_count(3))
>     .chain(Iter.from_count(2).map(lambda _: "unreachable"))
>     .take(5)
>     .collect(Seq)
> )
> assert chained == (1, 2, 3, 4, 5)
> ```

### `collect[R](collector: Callable[[Iterator[T]], R]) -> R`

Consume the `Iterator` into the *collector* type or function.

The most basic pattern in which `collect()` is used is to turn one collection into another.

You take a collection, call [`iter()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterable/index.md#pyochain.abc._iterable.PyoIterable.iter> "            iter[I]() -> PyoIterator[I]") on it, do a bunch of transformations, and then `collect()` at the end.

The *collector* can be any `Callable` that takes an `Iterator[T]` as an input.

This is equivalent to [`mixins.Pipe.pipe`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/mixins/index.md#pyochain.mixins.Pipe.pipe> "            pipe[**P, R](func: Callable[Concatenate[Self, P], R], *args: P.args, **kwargs: P.kwargs) -> R") at runtime, but with a more idiomatic name, and better performance (no args/kwargs unpacking).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `collector` | `Callable[[Iterator[T]], R]` | Function\|type that can take an `Iterator` as input. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of the *collector* output. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Range, Vec, Dict
>
> data = Range(4)
> assert data.iter().collect(list) == [0, 1, 2, 3]
> assert data.iter().collect(Vec) == Vec(0, 1, 2, 3)
> assert data.iter().map(str).enumerate().collect(dict) == {
>     0: "0",
>     1: "1",
>     2: "2",
>     3: "3",
> }
> ```
>
> Sometimes type checkers can't infer the type of the collector, in which case you can use an explicit type annotation to help them out.
>
> In the example below, without the annotation in `collect()`,
>
> BasedPyright infer `data` as `Seq[Result[int, Any] | Result[Any, int]]` because of the conditional expression in the [`map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]"), which is not very useful.
>
> ```
> from pyochain import Range, Seq, Ok, Err, Result
>
> data = (
>     Range(5)
>     .iter()
>     .map(lambda x: Ok(x) if x % 2 == 0 else Err(x))
>     .collect(Seq[Result[int, int]])
> )
> assert data == Seq(Ok(0), Err(1), Ok(2), Err(3), Ok(4))
> ```
>
> Strictly speaking, this is equivalent to annotating the variable at the beginning, but some may prefer this style to keep the type information close to the actual collection operation.
>
> This notably avoid repetition if you collect anything else than the default `Seq` type.

### `collect_into(collection: MutableSequence[T]) -> MutableSequence[T]`

```
collect_into[S](collection: Vec[S]) -> Vec[S]
```

```
collect_into[S](
    collection: PyoMutableSequence[S],
) -> PyoMutableSequence[S]
```

```
collect_into[S](collection: list[S]) -> list[S]
```

Collects all the items from the `Iterator` into a `MutableSequence`.

The `MutableSequence` is then returned, so the call chain can be continued.

This is useful when you already have a `MutableSequence` and want to add the `Iterator` items to it.

This method is a convenience method to call `MutableSequence.extend()`, but instead of being called on a `MutableSequence`, it's called on an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `collection` | `MutableSequence[T]` | A mutable collection to collect items into. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `MutableSequence[T]` | The same mutable collection passed as argument, now containing the collected items. |

> [!NOTE]
>
> **Example**
>
> Basic usage:
>
> ```
> from pyochain import Seq, Iter, Vec
>
> a = Seq(2, 3)
> vec = Vec(1)
> b = a.iter().map(lambda x: x * 2).collect_into(vec)
> assert b == Vec(1, 4, 6)
> c = a.iter().map(lambda x: x * 10).collect_into(vec)
> assert c == Vec(1, 4, 6, 20, 30)
> ```
>
> The returned mutable sequence can be used to continue the call chain:
>
> ```
> from pyochain import Seq, Vec
>
> a = Seq(1, 2, 3)
> vec = Vec()
> assert a.iter().collect_into(vec).len() == vec.len()
> assert a.iter().collect_into(vec).len() == vec.len()
> ```

### `combinations(r: int) -> PyoIterator[tuple[T, ...]]`

```
combinations(r: Literal[2]) -> PyoIterator[tuple[T, T]]
```

```
combinations(r: Literal[3]) -> PyoIterator[tuple[T, T, T]]
```

```
combinations(
    r: Literal[4],
) -> PyoIterator[tuple[T, T, T, T]]
```

```
combinations(
    r: Literal[5],
) -> PyoIterator[tuple[T, T, T, T, T]]
```

```
combinations(r: int) -> PyoIterator[tuple[T, ...]]
```

Return an `Iterator` of `tuple` with **r** elements of type `T`.

The output is a subsequence of [`product()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.product> "            product(*iterables: Iterable[Any], repeat: int = 1) -> PyoIterator[tuple[Any, ...]]"), keeping only entries that are subsequences of the `Iterator`.

The length of the output is given by `math.comb()` which computes the following:

`n! / r! / (n - r)!` when `0 ≤ r ≤ n` or zero when `r > n`.

The combination `tuples` are emitted in lexicographic order according to the order of the `Iterator`.

If the latter is sorted, the output tuples will be produced in sorted order.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `r` | `int` | Length of each combination. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[T, ...]]` | An `Iterator` of combinations. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Iter, Range
>
> a = Iter("ABCD").combinations(2).collect(Seq)
> assert a == (
>     ("A", "B"),
>     ("A", "C"),
>     ("A", "D"),
>     ("B", "C"),
>     ("B", "D"),
>     ("C", "D"),
> )
> b = Range(4).iter().combinations(3).collect(Seq)
> assert b == (
>     (0, 1, 2),
>     (0, 1, 3),
>     (0, 2, 3),
>     (1, 2, 3),
> )
>
> combined = Seq(1, 2, 3).iter().combinations(2).collect(Seq)
> assert combined == ((1, 2), (1, 3), (2, 3))
> ```

### `combinations_with_replacement(r: int) -> PyoIterator[tuple[T, ...]]`

```
combinations_with_replacement(
    r: Literal[2],
) -> PyoIterator[tuple[T, T]]
```

```
combinations_with_replacement(
    r: Literal[3],
) -> PyoIterator[tuple[T, T, T]]
```

```
combinations_with_replacement(
    r: Literal[4],
) -> PyoIterator[tuple[T, T, T, T]]
```

```
combinations_with_replacement(
    r: Literal[5],
) -> PyoIterator[tuple[T, T, T, T, T]]
```

Return r length subsequences of elements from the `Iterator`, allowing individual elements to be repeated more than once.

The output is a subsequence of [`product()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.product> "            product(*iterables: Iterable[Any], repeat: int = 1) -> PyoIterator[tuple[Any, ...]]") that keeps only entries that are subsequences (with possible repeated elements) of the iterable.

The number of subsequence returned is:

`(n + r - 1)! / r! / (n - 1)!` when `n > 0`.

The combination tuples are emitted in lexicographic order according to the order of the `Iterator`.

If the `Iterator` is sorted, the output tuples will be produced in sorted order.

Elements are treated as unique based on their position, not on their value.

If the input elements are unique, the generated combinations will also be unique.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `r` | `int` | Length of each combination. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[T, ...]]` | An `Iterator` of combinations with replacement. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Seq, Iter
>
> a = Seq(1, 2, 3).iter().combinations_with_replacement(2).collect(Seq)
> assert a == ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
> b = Iter("ABC").combinations_with_replacement(2).collect(Seq)
> assert b == (
>     ("A", "A"),
>     ("A", "B"),
>     ("A", "C"),
>     ("B", "B"),
>     ("B", "C"),
>     ("C", "C"),
> )
> ```

### `compress(*selectors: bool) -> PyoIterator[T]`

Filter elements using a boolean selector iterable.

Stops when either the `Iterator` or selectors iterables have been exhausted

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*selectors` | `bool` | Boolean values indicating which elements to keep. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the items selected by the boolean selectors. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> data = Seq("ABCDEF")
> selectors = (1, 0, 1, 0, 1, 1)
> expected = ("A", "C", "E", "F")
> a = data.iter().compress(*selectors).collect(Seq)
> assert a == expected
> # Roughly equivalent to:
> b = (
>     data
>     .iter()
>     .zip(selectors)
>     .filter_star(lambda _, selector: selector)
>     .map_star(lambda x, _: x)
>     .collect(Seq)
> )
> assert b == expected
> ```

### `count() -> int`

Consume the `Iterator` and return the number of elements it contained.

Returns:

| Type | Description |
| --- | --- |
| `int` | The count of elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter
>
> data = Iter(1, 2, 3)
> assert data.count() == 3
> # data is now empty
> assert data.count() == 0
> ```

### `cycle() -> PyoIterator[T]`

Yield elements from the `Iterator` endlessly, saving a copy of each call to `next()`.

When the iterable is exhausted, return elements from the saved copy.

Thus, instead of stopping once all the elements have been yielded, the iterator will instead start again, from the beginning.

After iterating again, it will start at the beginning again. And again. And again. Forever.

Note that in case the original iterator is empty, the resulting iterator will also be empty.

You can use [`take`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.take> "            take(n: int) -> PyoIterator[T]") or [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") to limit the number of items taken.

**See Also**

[`repeat`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.repeat> "            repeat[O](obj: O, n: int | None = None) -> PyoIterator[O]           classmethod   ") to create an `Iterator` from a single element repeatedly.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | A new `Iterator` that cycles through the elements indefinitely. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, 2).iter().cycle().take(5).collect(Seq) == (1, 2, 1, 2, 1)
> assert Seq("ABC").iter().cycle().take(5).join("") == "ABCAB"
> ```

### `enumerate(start: int = 0) -> PyoIterator[tuple[int, T]]`

Return a `Iterator` of (index, value) pairs.

Each element will be a tuple a tuple containing a count, beginning at *start*, and the value yielded from the original `Iterator`.

> [!TIP]
>
> [`map_star`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map_star> "            map_star[*U, R](func: Callable[[*U], R]) -> PyoIterator[R]") can then be used for subsequent operations on the index and value.
>
> This keep the code clean and readable, without index access like `[0]` and `[1]` for inline lambdas.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int` | The starting index. Default to 0. | `0` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[int, T]]` | An `Iterator` of (index, value) pairs. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> fruits = Seq("apple", "banana", "cherry")
> out = fruits.iter().enumerate().collect(Seq)
> assert out == Seq((0, "apple"), (1, "banana"), (2, "cherry"))
> out2 = out.iter().map_star(lambda idx, val: (idx, val.upper())).collect(Seq)
> assert out2 == Seq((0, "APPLE"), (1, "BANANA"), (2, "CHERRY"))
> out3 = fruits.iter().enumerate(start=1).collect(Seq)
> assert out3 == Seq((1, "apple"), (2, "banana"), (3, "cherry"))
> ```

### `eq(other: Iterable[object]) -> bool`

Return `True` if **self** and *other* contain the same items in the same order.

Comparison is performed element by element.

Two `Iterable`s are equal only if:

- every compared pair of elements is equal
- and both iterables are exhausted at the same time

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` when both iterables yield the same sequence of values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Seq
>
> data = Range(1, 4)
> assert data.iter().eq((1, 2, 3)) and data.iter().eq(data)
> assert not data.iter().eq((1, 2, 4))
> assert not data.iter().eq((1, 2))
> ```

### `filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]`

```
filter[N](func: None = None) -> PyoIterator[N]
```

```
filter[R](func: Callable[[T], TypeIs[R]]) -> PyoIterator[R]
```

```
filter[R](
    func: Callable[[T], TypeGuard[R]],
) -> PyoIterator[R]
```

```
filter(
    func: Callable[[T], object] | None,
) -> PyoIterator[T]
```

Creates an `Iterator` with an optional closure to determine if an element should be yielded.

Given an element the closure must return `True` or `False`.

The returned `Iterator` will yield only the elements for which the closure returns `True`.

If no closure is provided, the elements are directly evaluated on their truthiness.

This means that empty collections, `0`, `False`, and `None` will be filtered out.

The closure can return a `TypeIs` or `TypeGuard` to narrow the type of the returned `Iterator`.

This won't have any runtime effect, but allows for better type inference.

> [!NOTE]
>
> `.filter(f).next()` is equivalent to [`.find(f)`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.find> "            find(predicate: Callable[[T], bool]) -> Option[T]").

**See Also**

[`filter_false`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter_false> "            filter_false[U](func: FilterFn[T, U] = None) -> PyoIterator[T] | PyoIterator[U]") for the complementary function that returns elements of the `Iterator` for which *func* is `False`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `FilterFn[T, R]` | Function to evaluate each item. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T] \| PyoIterator[R]` | An `Iterator` of the items that satisfy the predicate. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some
>
> data = Seq(1, 2, 3)
> assert data.iter().filter(lambda x: x > 1).collect(Seq) == Seq(2, 3)
> # See the equivalence of next and find:
> assert data.iter().filter(lambda x: x > 1).next() == Some(2)
> assert data.iter().find(lambda x: x > 1) == Some(2)
> # Using TypeIs to narrow type:
> from typing import TypeIs
>
> def _is_str(x: object) -> TypeIs[str]:
>     return isinstance(x, str)
>
> mixed_data = Seq(1, "two", 3.0, "four")
> assert mixed_data.iter().filter(_is_str).collect(Seq) == ("two", "four")
> maybe_none = Seq(1, None, 3, None)
> assert maybe_none.iter().filter().collect(Seq) == (1, 3)
> maybe_false = Seq(0, 1, False, 2, "", 3, None)
> assert maybe_false.iter().filter().collect(Seq) == (1, 2, 3)
> ```

### `filter_false[U](func: FilterFn[T, U] = None) -> PyoIterator[T] | PyoIterator[U]`

```
filter_false[N](func: None = None) -> PyoIterator[None]
```

```
filter_false[U](
    func: Callable[[T], TypeIs[U]],
) -> PyoIterator[U]
```

```
filter_false[U](
    func: Callable[[T], TypeGuard[U]],
) -> PyoIterator[U]
```

```
filter_false(func: Callable[[T], object]) -> PyoIterator[T]
```

Return elements for which **func** predicate is `False`.

If no closure is provided, returns the elements who return `False` when calling `__bool__` on them.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `FilterFn[T, U]` | Function to evaluate each item. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T] \| PyoIterator[U]` | An `Iterator` of the items that do not satisfy the predicate. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> a = Range(5).iter().filter_false(lambda x: x > 1).collect(Seq)
> assert a == (0, 1)
> b = Seq(1, 4, 6, 3, 8).iter().filter_false(lambda x: x < 5).collect(Seq)
> assert b == Seq(6, 8)
> # Count number of none values
> assert Seq(1, None, 2, None, 3).iter().filter_false().count() == 2
> ```

### `filter_map[R](func: Callable[[T], Option[R]]) -> PyoIterator[R]`

Creates an iterator that both filters and maps.

The returned iterator yields only the values for which the supplied closure returns Some(value).

`filter_map` can be used to make chains of `filter` and map more concise.

The example below shows how a `map().filter().map()` can be shortened to a single call to `filter_map`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], Option[R]]` | Function to apply to each item. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An iterable of the results where func returned [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some"). |

**See Also**

[`filter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter> "            filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]") with no closure provided if you want to filter out Python native `None` values.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Result, Ok, Err, Seq
>
> def _parse(s: str) -> Result[int, str]:
>     try:
>         return Ok(int(s))
>     except ValueError:
>         return Err(f"Invalid integer, got {s!r}")
>
> data = Seq("1", "two", "NaN", "four", "5")
> parsed = data.iter().filter_map(lambda s: _parse(s).ok()).collect(Seq)
> assert parsed == Seq(1, 5)
> # Equivalent to:
> parsed = (
>     data
>     .iter()
>     .map(lambda s: _parse(s).ok())
>     .filter(lambda s: s.is_some())
>     .map(lambda s: s.unwrap())
>     .collect(Seq)
> )
> assert parsed == Seq(1, 5)
> ```

### `filter_map_star[*U, R](func: Callable[[*U], Option[R]]) -> PyoIterator[R]`

Creates an iterator that both filters and maps, where each element is an iterable.

Unlike [`.filter_map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter_map> "            filter_map[R](func: Callable[[T], Option[R]]) -> PyoIterator[R]"), which passes each element as a single argument, `.filter_map_star()` unpacks each element into positional arguments for the function.

In short, for each `element` in the sequence, it computes `func(*element)`.

This is useful after using methods like [`zip`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]"), [`product`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.product> "            product(*iterables: Iterable[Any], repeat: int = 1) -> PyoIterator[tuple[Any, ...]]"), or [`enumerate`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.enumerate> "            enumerate(start: int = 0) -> PyoIterator[tuple[int, T]]") that yield tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Option[R]]` | Function to apply to unpacked elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An iterable of the results where func returned [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some"). |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Result, Ok, Err, Seq
>
> data = Seq(("1", "10"), ("two", "20"), ("3", "thirty"))
>
> def _parse_pair(s1: str, s2: str) -> Result[tuple[int, int], str]:
>     try:
>         return Ok((int(s1), int(s2)))
>     except ValueError:
>         return Err(f"Invalid integer pair: {s1!r}, {s2!r}")
>
> parsed = (
>     data
>     .iter()
>     .filter_map_star(lambda s1, s2: _parse_pair(s1, s2).ok())
>     .collect(list)
> )
> assert parsed == [(1, 10)]
> ```

### `filter_star[*U](func: Callable[[*U], object]) -> PyoIterator[tuple[*U,]]`

```
filter_star[*U, *R](
    func: Callable[[*U], TypeIs[tuple[*R,]]],
) -> PyoIterator[tuple[*R,]]
```

```
filter_star[*U, *R](
    func: Callable[[*U], TypeGuard[tuple[*R,]]],
) -> PyoIterator[tuple[*R,]]
```

```
filter_star[*U](
    func: Callable[[*U], object],
) -> PyoIterator[tuple[*U,]]
```

Creates an `Iterator` which uses a closure **func** to determine if an element should be yielded, where each element is an iterable.

Unlike [`.filter()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter> "            filter[R, N](func: FilterFn[T, R] = None) -> PyoIterator[T] | PyoIterator[R]"), which passes each element as a single argument, `.filter_star()` unpacks each element into positional arguments for the **func**.

In short, for each element in the `Iterator`, it computes \`func(\*element)\`\`.

This is useful after using methods like [`.zip()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]"), [`.product()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.product> "            product(*iterables: Iterable[Any], repeat: int = 1) -> PyoIterator[tuple[Any, ...]]"), or [`.enumerate()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.enumerate> "            enumerate(start: int = 0) -> PyoIterator[tuple[int, T]]") that yield tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], object]` | Function to evaluate unpacked elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[*U,]]` | An `Iterator` of the items that satisfy the predicate. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq("apple", "banana", "cherry", "date")
> output = (
>     data
>     .iter()
>     .enumerate()
>     .filter_star(lambda index, _: index % 2 == 0)
>     .map_star(lambda _, fruit: fruit.title())
>     .collect(Seq)
> )
> assert output == ("Apple", "Cherry")
> ```

### `find(predicate: Callable[[T], bool]) -> Option[T]`

Searches for an element of an iterator that satisfies a `predicate`.

Takes a closure that returns true or false as `predicate`, and applies it to each element of the iterator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool]` | Function to evaluate each item. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The first element satisfying the predicate. `Some(value)` if found, [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Some
>
> def gt_five(x: int) -> bool:
>     return x > 5
>
> def gt_nine(x: int) -> bool:
>     return x > 9
>
> data = Range(10)
> assert data.iter().find(predicate=gt_five) == Some(6)
> assert data.iter().find(predicate=gt_nine).unwrap_or("missing") == "missing"
> ```

### `find_map[R](func: Callable[[T], Option[R]]) -> Option[R]`

Applies function to the elements of the `Iterator` and returns the first Some(R) result.

`.find_map(f)` is equivalent to `.filter_map(f).next()`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], Option[R]]` | Function to apply to each element, returning an [`Option[R]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] \| Null[T]"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[R]` | The first `Some(R)` result from applying `func`, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if no such result is found. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some, NONE, Option
>
> def _parse(s: str) -> Option[int]:
>     try:
>         return Some(int(s))
>     except ValueError:
>         return NONE
>
> assert Seq("lol", "NaN", "2", "5").iter().find_map(_parse) == Some(2)
> ```

### `flat_map[R](func: Callable[[T], Iterable[R]]) -> PyoIterator[R]`

Creates an `Iterator` that applies a function to each element of the original `Iterator` and flattens the result.

This is useful when the **func** you want to pass to [`.map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]") itself returns an iterable, and you want to avoid having nested iterables in the output.

This is equivalent to calling `.map(func).flatten()`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], Iterable[R]]` | Function to apply to each element. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An iterable of flattened transformed elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Seq
>
> out = Range(1, 4).iter().flat_map(range).collect(Seq)
> assert out == Seq(0, 0, 1, 0, 1, 2)
> ```

### `flat_map_star[*U, R](func: Callable[[*U], Iterable[R]]) -> PyoIterator[R]`

Unpacks each element of the `Iterator` into positional arguments for the **func**, applies the function, and flattens the result.

Same as [`flat_map`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.flat_map> "            flat_map[R](func: Callable[[T], Iterable[R]]) -> PyoIterator[R]"), but for iterables of tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Iterable[R]]` | Function to apply to each element. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An iterable of flattened transformed elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Seq
>
> fruits = Seq("apple", "banana", "cherry", "orange")
> qty = (2, 1, 0, 1)
> items = fruits.iter().zip(qty).flat_map_star(Iter.repeat).collect(Seq)
> assert items == Seq("apple", "apple", "banana", "orange")
> ```

### `flatten[U]() -> PyoIterator[U]`

```
flatten[U]() -> PyoIterator[U]
```

```
flatten() -> Never
```

Creates an `Iterator` that flattens nested structures.

This is useful when you have an `Iterator` of `Iterable` and you want to remove one level of indirection.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[U]` | An `Iterator` of flattened elements. |

> [!NOTE]
>
> **Example**
>
> Basic usage:
>
> ```
> from pyochain import Seq
>
> data = Seq((1, 2, 3, 4), (5, 6))
> flattened = data.iter().flatten().collect(Seq)
> assert flattened == Seq(1, 2, 3, 4, 5, 6)
> ```
>
> Mapping and then flattening:
>
> ```
> words = Seq("he", "l", "lo!")
> merged = words.iter().flatten().collect(Seq)
> assert merged == Seq("h", "e", "l", "l", "o", "!")
> ```
>
> Flattening only removes one level of nesting at a time:
>
> ```
> d3 = Seq(((1, 2), (3, 4)), ((5, 6), (7, 8)))
> d2 = d3.iter().flatten().collect(Seq)
> assert d2 == Seq((1, 2), (3, 4), (5, 6), (7, 8))
> d1 = d3.iter().flatten().flatten().collect(Seq)
> assert d1 == Seq(1, 2, 3, 4, 5, 6, 7, 8)
> ```
>
> Here we see that `flatten()` does not perform a “deep” flatten.
>
> Instead, only **one** level of nesting is removed.
>
> That is, if you `flatten()` a three-dimensional array, the result will be two-dimensional and not one-dimensional.
>
> To get a one-dimensional structure, you have to `flatten()` again.

### `fold[B](init: B, func: Callable[[B, T], B]) -> B`

Fold every element of the `Iterator` into an accumulator by applying an operation, returning the final result.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `init` | `B` | Initial value for the accumulator. | *required* |
| `func` | `Callable[[B, T], B]` | Function that takes the accumulator and current element, returning the new accumulator value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `B` | The final accumulated value. |

> [!NOTE]
>
> This is similar to [`reduce()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.reduce> "            reduce[S](func: Callable[[S, S], S]) -> S") but with an initial value.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> import operator
>
> data = Seq(1, 2, 3)
>
> assert data.iter().fold(0, operator.add) == 6
> assert data.iter().fold(10, operator.add) == 16
> assert Seq("a", "b", "c").iter().fold("", operator.add) == "abc"
> ```

### `fold_star[*U, B](init: B, func: Callable[[B, *U], B]) -> B`

Fold every element of the `Iterator` into an accumulator by applying an operation, returning the final result.

Use this when the items of the `Iterator` are themselves iterables (e.g., tuples), and you want to unpack them as arguments to the folding function.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `init` | `B` | Initial value for the accumulator. | *required* |
| `func` | `Callable[[B, *U], B]` | Function that takes the accumulator and current element, returning the new accumulator value. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `B` | The final accumulated value. |

> [!NOTE]
>
> This is similar to [`reduce`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.reduce> "            reduce[S](func: Callable[[S, S], S]) -> S") but with an initial value.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq((1, 2), (3, 4))
> assert data.iter().fold_star(0, lambda acc, x, y: acc + x + y) == 10
> data = Seq(("a", "b"), ("c", "d"))
> assert data.iter().fold_star("", lambda acc, x, y: acc + x + y) == "abcd"
> ```

### `for_each[**P](func: Callable[Concatenate[T, P], Any], *args: P.args, **kwargs: P.kwargs) -> None`

Consume the `Iterator` by applying a function to each element in the `Iterable`.

Is a terminal operation, and is useful for functions that have side effects, or when you want to force evaluation of a lazy `Iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[T, P], Any]` | Function to apply to each element. | *required* |
| `*args` | `P.args` | Positional arguments for the function. | `()` |
| `**kwargs` | `P.kwargs` | Keyword arguments for the function. | `{}` |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Vec
>
> out = Vec()
> Range(1, 4).iter().for_each(out.append)
> assert out == Vec(1, 2, 3)
> ```

### `for_each_star[*U](func: Callable[[*U], Any]) -> None`

Consume the `Iterator` by applying a function to each unpacked element in the `Iterable`.

Is a terminal operation, and is useful for functions that have side effects, or when you want to force evaluation of a lazy `Iterable`.

This is often used after methods like [`zip()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]") or [`enumerate()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.enumerate> "            enumerate(start: int = 0) -> PyoIterator[tuple[int, T]]") that yield tuples.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], Any]` | Function to apply to each unpacked element. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Vec
>
> vec = Vec[str]()
> names = Seq("Alice", "Bob", "Charlie", "Eve")
>
> _ = (
>     names
>     .iter()
>     .enumerate()
>     .for_each_star(lambda i, name: vec.append(f"{i}: {name}"))
> )
> assert vec == ["0: Alice", "1: Bob", "2: Charlie", "3: Eve"]
> ```

### `ge(other: Iterable[object]) -> bool`

Return `True` if **self** is lexicographically greater than or equal to *other*.

Comparison is performed element by element, like Python sequence ordering.

The first differing pair decides the result.

If all compared elements are equal and one iterable ends first, the longer iterable is considered greater.

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if **self** is greater than *other*, or equal to it. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
>
> assert data.iter().ge((1, 2))
> assert data.iter().ge(data)
> assert not data.iter().ge((1, 2, 4))
> ```

### `group_by(key: Callable[[T], Any] | None = None) -> PyoIterator[tuple[Any | T, PyoIterator[T]]]`

```
group_by(
    key: None = None,
) -> PyoIterator[tuple[T, PyoIterator[T]]]
```

```
group_by[K](
    key: Callable[[T], K],
) -> PyoIterator[tuple[K, PyoIterator[T]]]
```

```
group_by[K](
    key: Callable[[T], K] | None = None,
) -> PyoIterator[
    tuple[K, PyoIterator[T]] | tuple[T, PyoIterator[T]]
]
```

Make an `Iterator` that returns consecutive keys and groups from the iterable.

The values yielded are `(K, PyoIterator[T])` tuples, where the first element is the group key and the second element is an `Iterator` of type `T` over the group values.

The `Iterator` needs to already be sorted on the same key function.

This is due to the fact that it generates a new `Group` every time the value of the **key** function changes.

That behavior differs from SQL's `GROUP BY` which aggregates common elements regardless of their input order.

> [!WARNING]
>
> You must materialize the second element of the tuple immediately when iterating over groups.
>
> Because `.group_by()` uses Python's `itertools::groupby` under the hood, each group's iterator shares internal state.
>
> When you advance to the next group, the previous group's iterator becomes invalid and will yield empty results.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], Any] \| None` | Function computing a key value for each element. If `None`, this defaults to an identity function and returns the element unchanged. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[Any \| T, PyoIterator[T]]]` | An `Iterator` of `(key, value)` tuples. |

> [!NOTE]
>
> **Example**
>
> Simple usage:
>
> ```
> from pyochain import Seq
>
> out = (
>     Seq("AAAABBBCCDAABBB")
>     .iter()
>     .group_by()
>     .map_star(lambda k, _: k)
>     .collect(tuple)
> )
> assert out == ("A", "B", "C", "D", "A", "B")
> out = (
>     Seq("AAAABBBCCD")
>     .iter()
>     .group_by()
>     .map_star(lambda _, g: g.collect(list))
>     .collect(tuple)
> )
> assert out == (
>     ["A", "A", "A", "A"],
>     ["B", "B", "B"],
>     ["C", "C"],
>     ["D"],
> )
> ```
>
> `group_by` can let you compute complex operations very easily and efficiently.
>
> For example, if we want to group even and odd numbers, we can do it like this:
>
> ```
> from pyochain import Iter, Dict, Seq
> from operator import itemgetter
>
> # Example 1: Group even and odd numbers
> res = (
>     Iter
>     .from_count()  # create an infinite iterator of integers
>     .take(8)  # take the first 8
>     .map(lambda x: (x % 2 == 0, x))  # map to (is_even, value)
>     .sort_by(itemgetter(0))  # sort by is_even
>     .iter()  # Since sort collect to a Vec, we need to convert back to Iter
>     .group_by(itemgetter(0))  # group by is_even
>     # extract values from groups, discarding keys, and materializing them
>     .map_star(
>         lambda g, vals: (g, vals.map_star(lambda _, y: y).collect(Seq))
>     )
>     .collect(Dict)
> )
> assert res == Dict({False: Seq(1, 3, 5, 7), True: Seq(0, 2, 4, 6)})
> ```
>
> If we have a dataset who's items have a common key and who's already sorted by that key, we can easily perform grouped operations on it, like this:
>
> ```
> from pyochain import Seq
>
> data = Seq(
>     {"name": "Alice", "gender": "F"},
>     {"name": "Bob", "gender": "M"},
>     {"name": "Charlie", "gender": "M"},
>     {"name": "Dan", "gender": "M"},
> )
> # group by the gender key, and count the number of people in each group
> output = (
>     data
>     .iter()
>     .group_by(lambda x: x["gender"])
>     .map_star(lambda g, vals: (g, vals.count()))
>     .collect(Seq)
> )
> assert output == (("F", 1), ("M", 3))
> ```
>
> However, you must be careful to materialize the group values immediately when iterating over groups, see below how the values of the groups are empty::
>
> ```
> from pyochain import Seq
>
> groups = (
>     Seq("a1", "a2", "b1")
>     .iter()
>     .group_by(lambda x: x[0])
>     .collect(Seq)
>     .iter()
>     .map_star(lambda g, vals: (g, vals.collect(Seq)))
>     .collect(Seq)
> )
> assert groups == (("a", Seq()), ("b", Seq()))
> ```
>
> As such, the correct pattern is the following:
>
> ```
> from pyochain import Seq
>
> groups = (
>     Seq("a1", "a2", "b1", "b2")
>     .iter()
>     .group_by(lambda x: x[0])
>     # ✅ Materialize NOW
>     .map_star(lambda g, vals: (g, vals.collect(Seq)))
>     .collect(Seq)
> )
> assert groups == (("a", Seq("a1", "a2")), ("b", Seq("b1", "b2")))
> ```

### `gt(other: Iterable[object]) -> bool`

Return `True` if **self** is lexicographically strictly greater than *other*.

The first differing pair of elements decides the result.

If all compared elements are equal, the longer iterable is strictly greater than the shorter one.

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if **self** compares strictly after *other*. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
> assert data.iter().gt((1, 2))
> assert not data.iter().gt((1, 2, 9))
> assert not data.iter().gt((1, 2, 3))
> ```

### `intersperse[S](element: S) -> PyoIterator[S]`

Creates a new `Iterator` which places a copy of separator between adjacent items of the original iterator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `element` | `S` | The element to interpose between items. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[S]` | A new `Iterator` with the element interposed. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
> # Simple example with numbers
> a = data.iter().intersperse(0).collect(Seq)
> assert a == Seq(1, 0, 2, 0, 3)
> # Useful when chaining with other operations
> assert data.iter().intersperse(5).sum() == 16
> # Inserting separators between groups, then flattening
> a = (
>     Seq((1, 2), (3, 4), (5, 6))
>     .iter()
>     .intersperse([-1])
>     .flatten()
>     .collect(Seq)
> )
> assert a == Seq(1, 2, -1, 3, 4, -1, 5, 6)
> ```

### `is_sorted[U: SupportsComparison[Any]](*, reverse: bool = False, strict: bool = False) -> bool`

Returns `True` if the items of the `Iterator` are in sorted order.

The elements of the `Iterator` must support comparison operations.

The function returns `False` after encountering the first out-of-order item.

If there are no out-of-order items, the `Iterator` is exhausted.

Credits to **more-itertools** for the implementation.

**See Also**

[`is_sorted_by`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.is_sorted_by> "            is_sorted_by(key: Callable[[T], SupportsComparison[Any]], *, reverse: bool = False, strict: bool = False) -> bool") if your elements do not support comparison operations directly, or you want to sort based on a specific attribute or transformation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `reverse` | `bool` | Whether to check for descending order. | `False` |
| `strict` | `bool` | Whether to enforce strict sorting (no equal elements). | `False` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if items are sorted according to the criteria, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter
>
> assert Iter(1, 2, 3, 4, 5).is_sorted()
> ```
>
> If strict, tests for strict sorting, that is, returns False if equal elements are found:
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 2)
> assert data.iter().is_sorted()
> assert not data.iter().is_sorted(strict=True)
> ```

### `is_sorted_by(key: Callable[[T], SupportsComparison[Any]], *, reverse: bool = False, strict: bool = False) -> bool`

Returns `True` if the items of the `Iterator` are in sorted order according to the key function.

The function returns `False` after encountering the first out-of-order item.

If there are no out-of-order items, the `Iterator` is exhausted.

Credits to **more-itertools** for the implementation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], SupportsComparison[Any]]` | Function to extract a comparison key from each element. | *required* |
| `reverse` | `bool` | Whether to check for descending order. | `False` |
| `strict` | `bool` | Whether to enforce strict sorting (no equal elements). | `False` |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if items are sorted according to the criteria, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Seq
>
> assert Range(1, 6).iter().map(str).is_sorted_by(int)
> by_int = Seq(1, 5, 3).iter().map(str).is_sorted_by(int, reverse=True)
> assert not by_int
> ```
>
> If strict, tests for strict sorting, that is, returns False if equal elements are found:
>
> ```
> from pyochain import Seq
>
> data = Seq("1", "2", "2")
> assert data.iter().is_sorted_by(int)
> assert not data.iter().is_sorted_by(int, strict=True)
> ```

### `join(sep: str) -> str`

Join all elements of the `Iterator` into a single `str`, with a specified separator.

This is equivalent to the built-in `str.join()` method, but as a method on the `Iterator` itself.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `sep` | `str` | Separator to use between elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `str` | The joined string. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter
>
> assert Iter("a", "b", "c").join("-") == "a-b-c"
> ```

### `last() -> T`

Consume the `Iterator` and return it's last element.

> [!WARNING]
>
> This will never return if the `Iterator` is infinite.

Returns:

| Type | Description |
| --- | --- |
| `T` | The last element of the `Iterator`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Dict, Seq
>
> data = Dict(a=1, b=2, c=3)
> assert data.iter().last() == "c"
> # If you have a `Sequence`, you can use `PyoSequence::last` instead, which is more efficient.
> assert data.pipe(Seq).last() == "c"
> ```

### `le(other: Iterable[object]) -> bool`

Return `True` if **self** is lexicographically less than or equal to *other*.

Comparison is performed element by element, like Python sequence ordering.

The first differing pair decides the result.

If all compared elements are equal and one iterable ends first, the shorter iterable is considered smaller.

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if **self** is smaller than *other*, or equal to it. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
> assert not data.iter().le((1, 2))
> assert data.iter().le((1, 2, 3))
> assert data.iter().le((1, 3))
> ```

### `lt(other: Iterable[object]) -> bool`

Return `True` if **self** is lexicographically strictly less than *other*.

The first differing pair of elements decides the result.

If all compared elements are equal, a shorter iterable is strictly smaller than a longer one.

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if **self** compares strictly before *other*. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
> assert not data.iter().lt((1, 2))
> assert not data.iter().lt((1, 2, 3))
> assert data.iter().lt((1, 3))
> ```

### `map[R](func: Callable[[T], R]) -> PyoIterator[R]`

Apply a function **func** to each element of the `Iterator`.

If you are good at thinking in types, you can think of `map` like this:

- You have an `Iterator` that gives you elements of some type `A`
- You want an `Iterator` of some other type `B`
- Thenyou can use `.map()`, passing a closure **func** that takes an `A` and returns a `B`.

`map` is conceptually similar to a for loop.

However, as `map` is lazy, it is best used when you are already working with other `PyoIterator` instances.

If you are doing some sort of looping for a side effect, it is considered more idiomatic to use [`for_each`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.for_each> "            for_each[**P](func: Callable[Concatenate[T, P], Any], *args: P.args, **kwargs: P.kwargs) -> None") than `map().collect(Seq)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], R]` | Function to apply to each element. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An iterator of transformed elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, 2).iter().map(lambda x: x + 1).collect(Seq) == Seq(2, 3)
> # You can use methods on the class rather than on instance for convenience:
> data = Seq("a", "b", "c")
>
> a = data.iter().map(str.upper).collect(Seq)
> assert a == Seq("A", "B", "C")
> b = data.iter().map(lambda s: s.upper()).collect(Seq)
> assert b == Seq("A", "B", "C")
> ```

### `map_juxt(*funcs: Callable[[T], Any]) -> PyoIterator[tuple[Any, ...]]`

```
map_juxt[R1](
    func1: Callable[[T], R1],
) -> PyoIterator[tuple[R1]]
```

```
map_juxt[R1, R2](
    func1: Callable[[T], R1], func2: Callable[[T], R2]
) -> PyoIterator[tuple[R1, R2]]
```

```
map_juxt[R1, R2, R3](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
) -> PyoIterator[tuple[R1, R2, R3]]
```

```
map_juxt[R1, R2, R3, R4](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
) -> PyoIterator[tuple[R1, R2, R3, R4]]
```

```
map_juxt[R1, R2, R3, R4, R5](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
) -> PyoIterator[tuple[R1, R2, R3, R4, R5]]
```

```
map_juxt[R1, R2, R3, R4, R5, R6](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
    func6: Callable[[T], R6],
) -> PyoIterator[tuple[R1, R2, R3, R4, R5, R6]]
```

```
map_juxt[R1, R2, R3, R4, R5, R6, R7](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
    func6: Callable[[T], R6],
    func7: Callable[[T], R7],
) -> PyoIterator[tuple[R1, R2, R3, R4, R5, R6, R7]]
```

```
map_juxt[R1, R2, R3, R4, R5, R6, R7, R8](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
    func6: Callable[[T], R6],
    func7: Callable[[T], R7],
    func8: Callable[[T], R8],
) -> PyoIterator[tuple[R1, R2, R3, R4, R5, R6, R7, R8]]
```

```
map_juxt[R1, R2, R3, R4, R5, R6, R7, R8, R9](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
    func6: Callable[[T], R6],
    func7: Callable[[T], R7],
    func8: Callable[[T], R8],
    func9: Callable[[T], R9],
) -> PyoIterator[tuple[R1, R2, R3, R4, R5, R6, R7, R8, R9]]
```

```
map_juxt[R1, R2, R3, R4, R5, R6, R7, R8, R9, R10](
    func1: Callable[[T], R1],
    func2: Callable[[T], R2],
    func3: Callable[[T], R3],
    func4: Callable[[T], R4],
    func5: Callable[[T], R5],
    func6: Callable[[T], R6],
    func7: Callable[[T], R7],
    func8: Callable[[T], R8],
    func9: Callable[[T], R9],
    func10: Callable[[T], R10],
) -> PyoIterator[
    tuple[R1, R2, R3, R4, R5, R6, R7, R8, R9, R10]
]
```

```
map_juxt[R](
    *funcs: Callable[[T], R]
) -> PyoIterator[tuple[R, ...]]
```

Apply several functions to each item of the `Iterator`.

Returns a new `Iterator` where each item is a tuple of the results of applying each function to the original item.

This can be very handy to compute multiple transformations or properties of the same item in a single pass, without needing to iterate multiple times.

As such, this can be considered as an alternative to various patterns, such as [`for_each`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.for_each> "            for_each[**P](func: Callable[Concatenate[T, P], Any], *args: P.args, **kwargs: P.kwargs) -> None") and [`fold`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.fold> "            fold[B](init: B, func: Callable[[B, T], B]) -> B") with mutable collections, or [`map`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]") followed by [`zip`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]") to combine the results.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*funcs` | `Callable[[T], Any]` | Functions to apply to each item. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[Any, ...]]` | An `Iterator` of tuples containing the results of each function. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> def is_even(n: int) -> bool:
>     return n % 2 == 0
>
> def is_positive(n: int) -> bool:
>     return n > 0
>
> out = Seq(1, -2, 3).iter().map_juxt(is_even, is_positive).collect(Seq)
> assert out == Seq((False, True), (True, False), (False, True))
> ```
>
> If you need to pass additional args and kwargs to the functions, you can use `functools::partial` or create curried functions like this:
>
> ```
> from pyochain import Range
> from collections.abc import Callable
>
> def curried_add(a: int) -> Callable[[int], int]:
>     def fn(b: int) -> int:
>         return a + b
>
>     return fn
>
> out = (
>     Range(1, 4)
>     .iter()
>     .map_juxt(curried_add(10), curried_add(20))
>     .collect(Seq)
> )
> assert out == Seq((11, 21), (12, 22), (13, 23))
> ```
>
> You can then combine this with various other methods to perform complex transformations in a clean and efficient way, without needing to iterate multiple times or create intermediate collections.
>
> Example with [`filter_star`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.filter_star> "            filter_star[*U](func: Callable[[*U], object]) -> PyoIterator[tuple[*U,]]"):
>
> ```
> res = (
>     Range(5)
>     .iter()
>     .map_juxt(lambda x: x * 2, lambda x: x**2)
>     .filter_star(lambda double, square: double + square <= 5)
>     .collect(Seq)
> )
> assert res == Seq((0, 0), (2, 1))
> ```

### `map_star[*U, R](func: Callable[[*U], R]) -> PyoIterator[R]`

Applies a function to each element.where each element is a `tuple`.

Unlike [`.map()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map> "            map[R](func: Callable[[T], R]) -> PyoIterator[R]"), which passes each element as a single argument, `.map_star()` unpacks the tuple into positional arguments for the function.

In short, for each element in the `Iterator`, it computes `func(*element)`.

This is strictly equivalent to `itertools::starmap(func, self)`.

> [!NOTE]
>
> Always prefer using `.map_star()` over `.map()` when working with `Iterator` of `tuple` elements.
>
> Not only it is more readable, but it's also much more performant (up to 30% faster in benchmarks).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[*U], R]` | Function to apply to unpacked elements. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` of results from applying the function to unpacked elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> def make_sku(color: str, size: str) -> str:
>     return f"{color}-{size}"
>
> data = Seq("blue", "red")
> a = data.iter().product(["S", "M"]).map_star(make_sku).collect(Seq)
> assert a == ("blue-S", "blue-M", "red-S", "red-M")
> # This is equivalent to:
> b = data.iter().product(["S", "M"]).map(lambda x: make_sku(*x)).collect(Seq)
> assert b == ("blue-S", "blue-M", "red-S", "red-M")
> ```

### `map_while[R](func: Callable[[T], Option[R]]) -> PyoIterator[R]`

Creates an `Iterator` that both yields elements based on a predicate and maps.

`map_while()` takes a closure *func* as an argument.

It will call this closure on each element of the `Iterator`, and yield elements while it returns `Some(_)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[T], Option[R]]` | Function to apply to each element\`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` of transformed elements until [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") is encountered. |

Examples:

Basic usage:

```
from pyochain import Vec, Some, NONE

a = Vec(-1, 4, 0, 1)

def checked_divide(x: int) -> Option[int]:
    if x == 0:
        return NONE
    return Some(16 // x)

iterator = a.iter().map_while(checked_divide)

assert iterator.next() == Some(-16)
assert iterator.next() == Some(4)
assert iterator.next().is_none()
```

Here's the same example, but with take\_while and map:

```
a = Vec(-1, 4, 0, 1)

iterator = (
    a
    .iter()
    .map(checked_divide)
    .take_while(lambda x: x.is_some())
    .map(lambda x: x.unwrap())
)

assert iterator.next() == Some(-16)
assert iterator.next() == Some(4)
assert iterator.next().is_none()
```

Stopping after an initial None:

```
from pyochain import Result, Ok, Err

a = Vec(0, 1, 2, -3, 4, 5, -6)

def check_positive(x: int) -> Result[int, str]:
    if x < 0:
        return Err("Negative value cannot be converted to u32")
    return Ok(x)

iterator = a.iter().map_while(lambda x: check_positive(x).ok())
vec = iterator.collect(Vec)

# We have more elements that are positive (such as 4, 5),
# but `map_while` returned `NONE` for `-3` (as the `predicate` returned `None`).
assert vec == [0, 1, 2]
```

Because map\_while() needs to look at the value in order to see if it should be included or not, consuming iterators will see that it is removed:

```
a = Vec(1, 2, -3, 4)
iterator = a.iter()

result = iterator.map_while(lambda n: u32_try_from(n).ok()).collect(Vec)

assert result == [1, 2]

result = iterator.collect(Vec)

assert result == [4]
```

The -3 is no longer there, because it was consumed in order to see if the iteration should stop, but wasn't placed back into the `Iterator`.

### `map_windows[R](length: int, func: Callable[..., R]) -> PyoIterator[R]`

```
map_windows(
    length: Literal[0], func: Callable[..., object]
) -> Never
```

```
map_windows[R](
    length: Literal[1], func: Callable[[tuple[T]], R]
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[2], func: Callable[[tuple[T, T]], R]
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[3], func: Callable[[tuple[T, T, T]], R]
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[4],
    func: Callable[[tuple[T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[5],
    func: Callable[[tuple[T, T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[6],
    func: Callable[[tuple[T, T, T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[7],
    func: Callable[[tuple[T, T, T, T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[8],
    func: Callable[[tuple[T, T, T, T, T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[9],
    func: Callable[[tuple[T, T, T, T, T, T, T, T, T]], R],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: Literal[10],
    func: Callable[
        [tuple[T, T, T, T, T, T, T, T, T, T]], R
    ],
) -> PyoIterator[R]
```

```
map_windows[R](
    length: int, func: Callable[[tuple[T, ...]], R]
) -> PyoIterator[R]
```

Calls the given *func* for each contiguous window of size *length* over `Self`.

The windows during mapping overlaps.

The provided function is called with the entire window as a single tuple argument.

The function must accept a tuple argument with the same length as the window.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `length` | `int` | The length of each window. | *required* |
| `func` | `Callable[[tuple[T, ...]], R]` | Function to apply to each window. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` over the outputs of *func*. |

Raises:

| Type | Description |
| --- | --- |
| `OverflowError` | If *length* \< 0. |
| `ValueError` | If *length* == 0. |

**See Also**

[`map_windows_star`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map_windows_star> "            map_windows_star[R](length: int, func: Callable[..., R]) -> PyoIterator[R]") for a version that unpacks the window into separate arguments.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> data = Seq(1, 2, 3, 4)
> summed = data.iter().map_windows(2, sum).collect(Seq)
> assert summed == Seq(3, 5, 7)
> lengths = data.iter().map_windows(3, len).collect(Seq)
> assert lengths == Seq(3, 3)
> ```

### `map_windows_star[R](length: int, func: Callable[..., R]) -> PyoIterator[R]`

```
map_windows_star(
    length: Literal[0], func: Callable[..., object]
) -> Never
```

```
map_windows_star[R](
    length: Literal[1], func: Callable[[T], R]
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[2], func: Callable[[T, T], R]
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[3], func: Callable[[T, T, T], R]
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[4], func: Callable[[T, T, T, T], R]
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[5], func: Callable[[T, T, T, T, T], R]
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[6],
    func: Callable[[T, T, T, T, T, T], R],
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[7],
    func: Callable[[T, T, T, T, T, T, T], R],
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[8],
    func: Callable[[T, T, T, T, T, T, T, T], R],
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[9],
    func: Callable[[T, T, T, T, T, T, T, T, T], R],
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: Literal[10],
    func: Callable[[T, T, T, T, T, T, T, T, T, T], R],
) -> PyoIterator[R]
```

```
map_windows_star[R](
    length: int, func: Callable[[*tuple[T, ...]], R]
) -> PyoIterator[R]
```

Similar to `map_windows`, but the provided function is called with each element of the window as separate arguments.

The signature of the function must match the length of the window.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `length` | `int` | The length of each window. | *required* |
| `func` | `Callable[[*tuple[T, ...]], R]` | Function to apply to each window. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` over the outputs of *func*. |

Raises:

| Type | Description |
| --- | --- |
| `OverflowError` | If *length* \< 0. |
| `ValueError` | If *length* == 0. |

**See Also**

[`map_windows`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map_windows> "            map_windows[R](length: int, func: Callable[..., R]) -> PyoIterator[R]") for a version that passes the entire window as a single tuple argument.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Iter
> import operator
>
> a = Iter("abcd").map_windows_star(2, lambda x, y: f"{x}+{y}").collect(Seq)
> assert a == Seq("a+b", "b+c", "c+d")
> b = Seq(1, 2, 3, 4).iter().map_windows_star(2, operator.add).collect(Seq)
> assert b == Seq(3, 5, 7)
> ```

### `map_with[R](func: Callable[..., R], *iterables: Iterable[Any]) -> PyoIterator[R]`

```
map_with[T1, R](
    func: Callable[[T, T1], R], iterable: Iterable[T1]
) -> PyoIterator[R]
```

```
map_with[T1, T2, R](
    func: Callable[[T, T1, T2], R],
    iterable: Iterable[T1],
    iter2: Iterable[T2],
) -> PyoIterator[R]
```

```
map_with[T1, T2, T3, R](
    func: Callable[[T, T1, T2, T3], R],
    iterable: Iterable[T1],
    iter2: Iterable[T2],
    iter3: Iterable[T3],
) -> PyoIterator[R]
```

```
map_with[T1, T2, T3, T4, R](
    func: Callable[[T, T1, T2, T3, T4], R],
    iterable: Iterable[T1],
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
) -> PyoIterator[R]
```

```
map_with[T1, T2, T3, T4, T5, R](
    func: Callable[[T, T1, T2, T3, T4, T5], R],
    iterable: Iterable[T1],
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
) -> PyoIterator[R]
```

```
map_with[T1, T2, T3, T4, T5, T6, R](
    func: Callable[[T, T1, T2, T3, T4, T5, T6], R],
    iterable: Iterable[T1],
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
) -> PyoIterator[R]
```

Applies a function to the elements of this `Iterator` and additional iterables.

The provided function must take as many arguments as the number of iterables provided (including **self**).

It is then applied to the items from all iterables in parallel.

The `Iterator` stops when the shortest iterable is exhausted.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[..., R]` | Function to apply to the elements of the iterables. | *required* |
| `*iterables` | `Iterable[Any]` | Additional iterables to zip with **self**. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[R]` | An `Iterator` of results from applying the function to the elements of the iterables. |

**See Also**

[`map_juxt`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map_juxt> "            map_juxt(*funcs: Callable[[T], Any]) -> PyoIterator[tuple[Any, ...]]") to apply multiple functions to the same elements of the `Iterator`.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> from dataclasses import dataclass
>
> @dataclass
> class Triangle:
>     x: int
>     y: int
>     z: int
>
> x = Seq(1, 2, 3)
> y = [4, 5, 6]
> z = [7, 8, 9]
> output = x.iter().map_with(Triangle, y, z).collect(Seq)
> assert output == Seq(
>     Triangle(x=1, y=4, z=7),
>     Triangle(x=2, y=5, z=8),
>     Triangle(x=3, y=6, z=9),
> )
> output_2 = x.iter().map_with(lambda a, b, c: a + b + c, y, z).collect(Seq)
> assert output_2 == Seq(12, 15, 18)
> ```

### `max[U: SupportsRichComparison]() -> U`

Return the maximum element of the `Iterator`.

The elements of the `Iterator` must support comparison operations.

For comparing elements using a custom **key** function, use [`max_by`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.max_by> "            max_by[U: SupportsRichComparison](key: Callable[[T], U]) -> T") instead.

If multiple elements are tied for the maximum value, the first one encountered is returned.

Returns:

| Type | Description |
| --- | --- |
| `U` | The maximum value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(3, 1, 2).iter().max() == 3
> ```

### `max_by[U: SupportsRichComparison](key: Callable[[T], U]) -> T`

Return the maximum element of the `Iterator` using a custom **key** function.

If multiple elements are tied for the maximum value, the first one encountered is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U]` | Function to extract a comparison key from each element. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The element with the maximum key value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> from dataclasses import dataclass
>
> @dataclass
> class Person:
>     name: str
>     age: int
>     is_student: bool
>
>     def get_discount(self) -> float:
>         return 0.1 if self.is_student else 0.0
>
> alice = Person("Alice", 30, False)
> bob = Person("Bob", 22, True)
> charlie = Person("Charlie", 25, False)
> persons = Seq(alice, bob, charlie)
>
> assert persons.iter().max_by(lambda p: p.age).name == "Alice"
> assert persons.iter().max_by(lambda p: p.name).name == "Charlie"
> assert persons.iter().max_by(Person.get_discount).name == "Bob"
> ```

### `min[U: SupportsRichComparison]() -> U`

Return the minimum of the `Iterator`.

The elements of the `Iterator` must support comparison operations.

For comparing elements using a custom **key** function, use [`min_by`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.min_by> "            min_by[U: SupportsRichComparison](key: Callable[[T], U]) -> T") instead.

If multiple elements are tied for the minimum value, the first one encountered is returned.

Returns:

| Type | Description |
| --- | --- |
| `U` | The minimum value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(3, 1, 2).iter().min() == 1
> ```

### `min_by[U: SupportsRichComparison](key: Callable[[T], U]) -> T`

Return the minimum element of the `Iterator` using a custom **key** function.

If multiple elements are tied for the minimum value, the first one encountered is returned.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], U]` | Function to extract a comparison key from each element. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `T` | The element with the minimum key value. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> from dataclasses import dataclass
>
> @dataclass
> class Person:
>     name: str
>     age: int
>     is_student: bool
>
>     def get_discount(self) -> float:
>         return 0.1 if self.is_student else 0.0
>
> alice = Person("Alice", 30, False)
> bob = Person("Bob", 22, True)
> charlie = Person("Charlie", 25, False)
> persons = Seq(alice, bob, charlie)
>
> assert persons.iter().min_by(lambda p: p.age).name == "Bob"
> assert persons.iter().min_by(lambda p: p.name).name == "Alice"
> assert persons.iter().min_by(Person.get_discount).name == "Alice"
> ```

### `ne(other: Iterable[object]) -> bool`

Return `True` if **self** and *other* differ in value or length.

This is the logical opposite of [`eq()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.eq> "            eq(other: Iterable[object]) -> bool").

The result becomes `True` as soon as:

- a pair of compared elements is not equal
- or one iterable ends before the other

> [!NOTE]
>
> This consumes any `Iterator` instances involved in the comparison, including **self** and *other* when *other* is itself an `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[object]` | Another `Iterable` to compare against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` when the two iterables are not equal. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range
>
> data = Range(1, 4)
>
> assert not data.iter().ne((1, 2, 3))
> assert data.iter().ne((1, 2, 4))
> assert data.iter().ne((1, 2))
> ```

### `next() -> Option[T]`

Return the next element in the `Iterator`.

The actual `__next__()` method must be conform to the Python `Iterator` Protocol, and is what will be actually called if you iterate over the `PyoIterator` instance.

`next` is a convenience method that wraps the result in an [`Option`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") to handle exhaustion gracefully, for custom use cases.

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | The next element in the iterator. [`Some[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some"), or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if the iterator is exhausted. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some, Null
>
> it = Seq(1, 2, 3).iter()
> assert it.next() == Some(1)
> assert it.next() == Some(2)
> assert it.next() == Some(3)
> # iterator is now exhausted
> assert it.next() is Null()
> ```

### `nth(n: int) -> Option[T]`

Return the nth item of the `Iterable` at the specified *n*.

This is similar to `__getitem__` but for lazy `Iterators`.

If *n* is out of bounds, returns [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The index of the item to retrieve. It must be a non-negative integer. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T]` | `Some(item)` at the specified *n*. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range
>
> data = Range(10)
> assert data.iter().nth(1).unwrap() == 1
> assert data.iter().nth(10).is_none()
> ```

### `pairwise() -> PyoIterator[tuple[T, T]]`

Return successive overlapping pairs from the `Iterator`.

The number of 2-tuples in the resulting `Iterator` will be one fewer than the number of inputs.

It will be empty if the current `Iterator` has fewer than two values.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[T, T]]` | An `Iterator` of pairs of consecutive elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, 2, 3).iter().pairwise().collect(Seq) == ((1, 2), (2, 3))
> assert Seq("ABCDEFG").iter().pairwise().collect(Seq) == (
>     ("A", "B"),
>     ("B", "C"),
>     ("C", "D"),
>     ("D", "E"),
>     ("E", "F"),
>     ("F", "G"),
> )
> ```

### `partition[S](predicate: Callable[[S], bool]) -> tuple[Vec[S], Vec[S]]`

Consumes the `Iterator`, creating two [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") from it.

The predicate passed to `partition()` can return true, or false.

`partition` returns a pair, all of the elements for which it returned `True`, and all of the elements for which it returned `False`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[S], bool]` | Function to determine partition boundaries. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `tuple[Vec[S], Vec[S]]` | The resulting pair of collections |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Range
>
> a, b = Range(1, 6).iter().partition(lambda x: x % 2 == 0)
> assert a == Vec(2, 4)
> assert b == Vec(1, 3, 5)
> ```

### `peekable[S]() -> Peekable[S]`

Creates an iterator which can use the peek and peek\_mut methods to look at the next element of the `Iterator` without consuming it.

See their documentation for more information.

Note that the underlying `Iterator` is still advanced when peek or peek\_mut are called for the first time.

In order to retrieve the next element, `next` is called on the underlying `Iterator`, hence any side effects (i.e. anything other than fetching the next value) of the `next` method will occur.

Returns:

| Type | Description |
| --- | --- |
| `Peekable[S]` | A new `Iterator` that allows peeking at the next element. |

Examples:

Basic usage:

```
from pyochain import Range, Some

xs = Range(1, 4)
iterator = xs.iter().peekable()

# peek() lets us see into the future
assert iterator.peek() == Some(1)
assert iterator.next() == Some(1)
assert iterator.next() == Some(2)

# we can peek() multiple times, the iterator won't advance
assert iterator.peek() == Some(3)
assert iterator.peek() == Some(3)
assert iterator.next() == Some(3)

# after the iterator is finished, so is peek()
assert iterator.peek().is_none()
assert iterator.next().is_none()
```

### `permutations(r: int | None = None) -> PyoIterator[tuple[T, ...]]`

```
permutations(r: Literal[2]) -> PyoIterator[tuple[T, T]]
```

```
permutations(r: Literal[3]) -> PyoIterator[tuple[T, T, T]]
```

```
permutations(
    r: Literal[4],
) -> PyoIterator[tuple[T, T, T, T]]
```

```
permutations(
    r: Literal[5],
) -> PyoIterator[tuple[T, T, T, T, T]]
```

Return successive *r* length permutations of elements from the `Iterator`.

The output is a subsequence of `product()` where entries with repeated elements have been filtered out.

The length of the output is given by `math.perm()` which computes:

`n! / (n - r)! when 0 ≤ r ≤ n or zero when r > n.`

The permutation tuples are emitted in lexicographic order according to the order of the current `Iterator`, i.e `Self`.

If `Self` is sorted, the output tuples will be produced in sorted order.

Elements are treated as unique based on their position, not on their value.

If `Self` elements are unique, there will be no repeated values within a permutation.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `r` | `int \| None` | Length of each permutation. If not specified or `None`, defaults to the length of `Self`, and all possible full-length permutations are generated. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[T, ...]]` | An `Iterator` of permutations. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> a = Seq(1, 2, 3).iter().permutations(2).collect(Seq)
> assert a == ((1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2))
>
> b = Range(3).iter().permutations().collect(Seq)
> assert b == (
>     (0, 1, 2),
>     (0, 2, 1),
>     (1, 0, 2),
>     (1, 2, 0),
>     (2, 0, 1),
>     (2, 1, 0),
> )
> ```

### `product(*iterables: Iterable[Any], repeat: int = 1) -> PyoIterator[tuple[Any, ...]]`

```
product(*, repeat: Literal[2]) -> PyoIterator[tuple[T, T]]
```

```
product(
    *, repeat: Literal[3]
) -> PyoIterator[tuple[T, T, T]]
```

```
product(
    *, repeat: Literal[4]
) -> PyoIterator[tuple[T, T, T, T]]
```

```
product(
    *, repeat: Literal[5]
) -> PyoIterator[tuple[T, T, T, T, T]]
```

```
product[T2](
    iter2: Iterable[T2],
) -> PyoIterator[tuple[T, T2]]
```

```
product[T2, T3](
    iter2: Iterable[T2], iter3: Iterable[T3]
) -> PyoIterator[tuple[T, T2, T3]]
```

```
product[T2, T3, T4](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
) -> PyoIterator[tuple[T, T2, T3, T4]]
```

```
product[T2, T3, T4, T5](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
) -> PyoIterator[tuple[T, T2, T3, T4, T5]]
```

```
product[T2, T3, T4, T5, T6](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
) -> PyoIterator[tuple[T, T2, T3, T4, T5, T6]]
```

```
product[T2, T3, T4, T5, T6, T7](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
    iter7: Iterable[T7],
) -> PyoIterator[tuple[T, T2, T3, T4, T5, T6, T7]]
```

```
product[T2, T3, T4, T5, T6, T7, T8](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
    iter7: Iterable[T7],
    iter8: Iterable[T8],
) -> PyoIterator[tuple[T, T2, T3, T4, T5, T6, T7, T8]]
```

```
product[T2, T3, T4, T5, T6, T7, T8, T9](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
    iter7: Iterable[T7],
    iter8: Iterable[T8],
    iter9: Iterable[T9],
) -> PyoIterator[tuple[T, T2, T3, T4, T5, T6, T7, T8, T9]]
```

```
product[T2, T3, T4, T5, T6, T7, T8, T9, T10](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    iter6: Iterable[T6],
    iter7: Iterable[T7],
    iter8: Iterable[T8],
    iter9: Iterable[T9],
    iter10: Iterable[T10],
) -> PyoIterator[
    tuple[T, T2, T3, T4, T5, T6, T7, T8, T9, T10]
]
```

```
product[S](
    *iterables: Iterable[S], repeat: int = ...
) -> PyoIterator[tuple[S, ...]]
```

Computes the Cartesian product with other `Iterable`.

Roughly equivalent to nested for-loops as an `Iterator` method.

```
from pyochain import Iter

assert Iter.once("A").iter().product("B").collect(tuple) == tuple(
    (x, y) for x in "A" for y in "B"
)
```

The nested loops cycle like an odometer with the rightmost element advancing on every iteration.

This pattern creates a lexicographic ordering so that if the input iterables are sorted, the product tuples are emitted in sorted order.

To compute the product of the current `Iterator` with itself, specify the number of repetitions with the optional repeat keyword argument.

```
from pyochain import Seq

x = Seq(["A"])
a = x.iter().product(repeat=4).collect(Seq)
b = x.iter().product(x, x, x).collect(Seq)
assert a == b
```

Before `product()` runs, it completely consumes the input iterables, keeping pools of values in memory to generate the products.

Accordingly, it is only useful with finite inputs.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*iterables` | `Iterable[Any]` | Other iterables to compute the Cartesian product with. | `()` |
| `repeat` | `int` | The number of repetitions of the Cartesian product. | `1` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[Any, ...]]` | An iterable of tuples containing elements from the Cartesian product. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range, Iter
>
> colors = Seq("blue", "red")
> sizes = Seq("S", "M")
> a = colors.iter().product(sizes).collect(Seq)
> assert a == (("blue", "S"), ("blue", "M"), ("red", "S"), ("red", "M"))
> b = (
>     colors
>     .iter()
>     .product(sizes)
>     .map_star(lambda color, size: f"{color}-{size}")
>     .collect(Seq)
> )
> assert b == ("blue-S", "blue-M", "red-S", "red-M")
> c = (
>     Range(1, 4)
>     .iter()
>     .product((10, 20))
>     .filter_star(lambda a, b: a * b >= 40)
>     .collect(Seq)
> )
> assert c == ((2, 20), (3, 20))
> d = (
>     Seq(26, 33)
>     .iter()
>     .product(("Michael", "Sophie"), ["Engineer"])
>     .map_star(
>         lambda age, name, profession: f"{name} is {age} and is {profession}"
>     )
>     .collect(tuple)
> )
> assert d == (
>     "Michael is 26 and is Engineer",
>     "Sophie is 26 and is Engineer",
>     "Michael is 33 and is Engineer",
>     "Sophie is 33 and is Engineer",
> )
> e = Seq("blue", "red").iter().product(repeat=2).collect(Seq)
> assert e == (
>     ("blue", "blue"),
>     ("blue", "red"),
>     ("red", "blue"),
>     ("red", "red"),
> )
> ```

### `reduce[S](func: Callable[[S, S], S]) -> S`

Apply a function of two arguments cumulatively to the items of an iterable, from left to right.

This effectively reduces the `Iterator` to a single value.

If initial is present, it is placed before the items of the `Iterator` in the calculation.

It then serves as a default when the `Iterator` is empty.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[S, S], S]` | Function to apply cumulatively to the items of the iterable. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `S` | Single value resulting from cumulative reduction. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range
>
> assert Range(1, 4).iter().reduce(lambda a, b: a + b) == 6
> ```

### `scan[U](initial: U, func: Callable[[U, T], Option[U]]) -> PyoIterator[U]`

Transform elements by sharing state between iterations.

`scan` takes two arguments:

```
- an **initial** value which seeds the internal state
- a **func** with two arguments
```

The first being a reference to the internal state and the second an iterator element.

The **func** can assign to the internal state to share state between iterations.

On iteration, the **func** will be applied to each element of the iterator and the return value from the func, an Option, is returned by the next method.

Thus the **func** can return `Some(value)` to yield value, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") to end the iteration.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `initial` | `U` | Initial state. | *required* |
| `func` | `Callable[[U, T], Option[U]]` | Function that takes the current state and an item, and returns an Option. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[U]` | An iterable of the yielded values. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Some, NONE, Range, Seq, Option
>
> def accumulate_until_limit(state: int, item: int) -> Option[int]:
>     new_state = state + item
>     match new_state:
>         case _ if new_state <= 10:
>             return Some(new_state)
>         case _:
>             return NONE
>
> out = Range(1, 6).iter().scan(0, accumulate_until_limit).collect(Seq)
> assert out == Seq(1, 3, 6, 10)
> ```

### `skip(n: int) -> PyoIterator[T]`

Create an `Iterator` that skips the first n elements.

skip(**n**) skips elements until n elements are skipped or the end of the `Iterator` is reached (whichever happens first).

After that, all the remaining elements are yielded.

In particular, if the original `Iterator` is too short, then the returned `Iterator` is empty.

If **n** is negative or zero, the original `Iterator` is returned unchanged.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Number of elements to skip. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the remaining elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
>
> assert data.iter().skip(1).collect(Seq) == Seq(2, 3)
> assert data.iter().skip(5).collect(Seq).is_empty()
> assert data.iter().skip(0).collect(Seq) == Seq(1, 2, 3)
> ```

### `skip_while(predicate: Callable[[T], object]) -> PyoIterator[T]`

Skip elements from the `Iterator` while the *predicate* is `True`.

Afterwards, returns every element.

Note this does not produce any output until the predicate first becomes false, so this `Iterator` may have a lengthy start-up time.

> [!NOTE]
>
> This is strictly equivalent to `itertools::dropwhile(predicate, iterable)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], object]` | Function to evaluate each item. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the items after skipping those for which the predicate is true. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> out = Seq(1, 2, 0, -1).iter().skip_while(lambda x: x > 0).collect(Seq)
> assert out == Seq(0, -1)
> ```

### `slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]`

Make an `Iterator` that returns selected elements from the iterable.

Works like sequence slicing but does not support negative values for *start*, *stop*, or *step*.

Elements are returned consecutively unless *step* is set higher than one which results in items being skipped.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| None` | Starting index. If zero or `None`, iteration starts at zero. Otherwise, elements from the `Iterator` are skipped until start is reached | `None` |
| `stop` | `int \| None` | Ending index. If `None`, iteration continues until the input is exhausted, if at all. Otherwise, it stops at the specified position. | `None` |
| `step` | `int \| None` | Step size for the slice. Defaults to one. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the sliced items. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> txt = Seq("ABCDEFG")
>
> assert txt.iter().slice(stop=2).join("") == "AB"
> assert txt.iter().slice(2, 4).join("") == "CD"
> assert txt.iter().slice(2, None).join("") == "CDEFG"
> assert txt.iter().slice(0, None, 2).join("") == "ACEG"
>
> data = Range(1, 6)
>
> assert data.iter().slice(1, 4).collect(Seq) == (2, 3, 4)
> assert data.iter().slice(step=2).collect(Seq) == (1, 3, 5)
> assert data.iter().slice().collect(Seq) == (1, 2, 3, 4, 5)
> ```

### `sort[U: SupportsRichComparison](*, reverse: bool = False) -> Vec[U]`

Sort the elements of the `Iterator`.

The elements must support rich comparison operations (i.e., they must implement the necessary comparison dunder methods).

This is strictly equivalent to `sorted(iterable, reverse=reverse)`.

> [!NOTE]
>
> This method must consume the entire `Iterator` to perform the sort.
>
> The result is a new [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") over the sorted sequence.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `reverse` | `bool` | Whether to sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Vec[U]` | A `Vec` with elements sorted. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> assert Vec(3, 1, 2).iter().sort() == Vec(1, 2, 3)
> ```

### `sort_by[S](key: Callable[[S], SupportsRichComparison], *, reverse: bool = False) -> Vec[S]`

Sort the elements of the sequence transformed by the key function.

> [!NOTE]
>
> This method must consume the entire `Iterator` to perform the sort.
>
> The result is a new [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec") over the sorted sequence.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[S], SupportsRichComparison]` | Function to extract a comparison key from each element. | *required* |
| `reverse` | `bool` | Whether to sort in descending order. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `Vec[S]` | A `Vec` with elements sorted. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Vec
>
> str_numbers = Seq("3", "1", "2")
> assert str_numbers.iter().sort_by(int) == Vec("1", "2", "3")
> assert str_numbers.iter().sort_by(int, reverse=True) == Vec("3", "2", "1")
> from dataclasses import dataclass
>
> @dataclass
> class Person:
>     name: str
>     age: int
>
> peoples = Seq(Person("Alice", 30), Person("Bob", 25), Person("Charlie", 35))
> sorted_names = (
>     peoples
>     .iter()
>     .sort_by(lambda x: x.age)
>     .iter()
>     .map(lambda x: x.name)
>     .collect(Seq)
> )
> assert sorted_names == Seq("Bob", "Alice", "Charlie")
> ```

### `step_by(step: int) -> PyoIterator[T]`

Creates an `Iterator` starting at the same point, but stepping by the given **step** at each iteration.

> [!NOTE]
>
> The first element of the iterator will always be returned, regardless of the **step** given.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `step` | `int` | Step size for selecting items. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of every nth item. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> out = Seq(0, 1, 2, 3, 4, 5).iter().step_by(2).collect(Seq)
> assert out == Seq(0, 2, 4)
> ```

### `sum[T1: SupportsSumWithNoDefaultGiven, A1: SupportsAnyAdd, A2: SupportsAnyAdd](start: int | T1 | A2 = 0) -> int | T1 | A1 | A2`

```
sum(start: int = 0) -> int
```

```
sum(start: int = 0) -> int
```

```
sum[T1: SupportsSumWithNoDefaultGiven]() -> T1 | Literal[0]
```

```
sum[A1: SupportsAnyAdd, A2: SupportsAnyAdd](
    start: A2,
) -> A1 | A2
```

Return the sum of the `Iterator`.

If the `Iterator` is empty (i.e., yields no elements), return the value of `start` (which defaults to `0`).

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| T1 \| A2` | The value to return if the `Iterator` is empty. | `0` |

Returns:

| Type | Description |
| --- | --- |
| `int \| T1 \| A1 \| A2` | The sum of all elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> data = Vec(1, 2, 3)
>
> assert data.iter().sum() == 6
> data.clear()
> assert data.iter().sum() == 0
> assert data.iter().sum(10) == 10
> ```

### `tail(n: int) -> PyoIterator[T]`

Return an `Iterator` of the last **n** elements of the `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Number of elements to return. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` containing the last **n** elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range
>
> assert Range(10).iter().tail(2).collect(tuple) == (8, 9)
> ```

### `take(n: int) -> PyoIterator[T]`

Creates an iterator that yields the first n elements, or fewer if the underlying iterator ends sooner.

`Iter.take(n)` yields elements until n elements are yielded or the end of the iterator is reached (whichever happens first).

The returned iterator is either:

- A prefix of length n if the original iterator contains at least n elements
- All of the (fewer than n) elements of the original iterator if it contains fewer than n elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | Number of elements to take. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the first n items. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
>
> assert data.iter().take(2).collect(Seq) == Seq(1, 2)
> assert data.iter().take(5).collect(Seq) == Seq(1, 2, 3)
> ```

### `take_while(predicate: Callable[[T], object]) -> PyoIterator[T]`

Yield elements from the `Iterator` as long as the predicate evaluates to `True`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], object]` | Function to evaluate each item. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the items taken while the predicate is true. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> a = Seq(1, 2, 0).iter().take_while(lambda x: x > 0).collect(Seq)
> assert a == (1, 2)
>
> b = Seq(1, 4, 6, 3, 8).iter().take_while(lambda x: x < 5).collect(Seq)
> assert b == (1, 4)
> ```

### `tee(n: int = 2) -> tuple[PyoIterator[T], ...]`

Split `Self` into `n` new independants `Iterators`.

When the input iterable is already a tee iterator object, all members of the return tuple are constructed as if they had been produced by the upstream tee() call.

This “flattening step” allows nested tee() calls to share the same underlying data chain and to have a single update step rather than a chain of calls.

tee iterators are not threadsafe.

A `RuntimeError` may be raised when simultaneously using iterators returned by the same `tee()` call, even if the original `Iterator` is threadsafe.

This `Iterator` may require significant auxiliary storage (depending on how much temporary data needs to be stored).

In general, if one `Iterator` uses most or all of the data before another `Iterator` starts, it is faster to use [`collect()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.collect> "            collect[R](collector: Callable[[Iterator[T]], R]) -> R") instead of `tee()`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `n` | `int` | The number of new `Iterators` to create. Defaults to 2. | `2` |

Returns:

| Type | Description |
| --- | --- |
| `tuple[PyoIterator[T], ...]` | A tuple of `n` new `Iterators` that can be used independently. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some
>
> data = Seq(1, 2, 3)
> it1, it2 = data.iter().tee()
>
> assert it1.collect(Seq) == data
> assert it2.collect(Seq) == data
> ```
>
> The flattening property makes tee iterators efficiently peekable:
>
> ```
> from pyochain import Iter
> from pyochain.abc import PyoIterator
>
> def lookahead[T](tee_iterator: PyoIterator[T]) -> Option[T]:
>     '''Return the next value without moving the input forward'''
>     [forked_iterator] = tee_iterator.tee(1)
>     return forked_iterator.next()
>
> iterator = Iter("abcdef")
> # Make the input peekable
> [iterator] = iterator.tee(1)
> # Move the iterator forward
> assert iterator.next() == Some("a")
> # Check next value
> assert lookahead(iterator) == Some("b")
> # Continue moving forward
> assert iterator.next() == Some("b")
> ```

### `try_collect[U]() -> Option[Vec[U]]`

```
try_collect[U]() -> Option[Vec[U]]
```

```
try_collect[U, E]() -> Option[Vec[U]]
```

Fallibly transforms **self** into a [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), short circuiting if a failure is encountered.

`try_collect()` is a variation of [`collect()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.collect> "            collect[R](collector: Callable[[Iterator[T]], R]) -> R") that allows fallible conversions during collection.

Its main use case is simplifying conversions from iterators yielding [`Option[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Option> "            Option[T] = Some[T] | Null[T]") or [`Result[T, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") into `Option[Vec[T]]`.

Also, if a failure is encountered during `try_collect()`, the `Iterator` is still valid and may continue to be used, in which case it will continue iterating starting after the element that triggered the failure.

See the last example below for an example of how this works.

> [!NOTE]
>
> This method return `Vec[U]` instead of being customizable, because the underlying data structure must be mutable in order to build up the collection.

Returns:

| Type | Description |
| --- | --- |
| `Option[Vec[U]]` | [`Some[Vec[U]]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some") if all elements were successfully collected, or [`NONE`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.NONE> "            NONE: Final[Null[Any]] = ...           module-attribute   ") if a failure was encountered. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Range, Some, Ok, Err, NONE, Vec, Option, Seq, Iter
>
> # Successfully collecting an iterator of Option[int] into Option[Vec[int]]:
> assert Range(1, 4).iter().map(Some).try_collect().unwrap() == Vec(1, 2, 3)
> # Failing to collect in the same way:
> assert Seq(Some(1), Some(2), NONE, Some(3)).iter().try_collect().is_none()
>
> # A similar example, but with Result:
> Range(1, 4).iter().map(Ok).try_collect().unwrap() == Vec(1, 2, 3)
> assert Seq(Ok(1), Err("error"), Ok(3)).iter().try_collect().is_none()
>
> def external_fn(x: int) -> Option[int]:
>     if x % 2 == 0:
>         return Some(x)
>     return NONE
>
> assert Range(1, 5).iter().map(external_fn).try_collect().is_none()
> # Demonstrating that the iterator remains usable after a failure:
> it = Iter(Some(1), NONE, Some(3), Some(4))
> assert it.try_collect().is_none()
> assert it.try_collect().unwrap() == Vec(3, 4)
> ```

### `try_find[E](predicate: Callable[[T], Result[bool, E]]) -> Result[Option[T], E]`

Applies a function returning [`Result[bool, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] | Err[T, E]") to find first matching element.

Short-circuits: stops at the first successful `True` or on the first error.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], Result[bool, E]]` | Function returning a `Result[bool, E]`. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[Option[T], E]` | The first matching element, or the first error. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Result, Err, Range, Some
>
> def is_even(x: int) -> Result[bool, str]:
>     return Ok(x % 2 == 0) if x >= 0 else Err("negative number")
>
> assert Range(1, 6).iter().try_find(is_even).unwrap().unwrap() == 2
> ```

### `try_fold[B, E](init: B, func: Callable[[B, T], Result[B, E]]) -> Result[B, E]`

Folds every element into an accumulator, short-circuiting on error.

Applies **func** cumulatively to items and the accumulator.

If **func** returns an error, stops and returns that error.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `init` | `B` | Initial accumulator value. | *required* |
| `func` | `Callable[[B, T], Result[B, E]]` | Function that takes the accumulator and element, returns a [`Result[B, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[B, E]` | Final accumulator or the first error. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result, Range, Iter, Seq
>
> def checked_add(acc: int, x: int) -> Result[int, str]:
>     new_val = acc + x
>     if new_val > 100:
>         return Err("overflow")
>     else:
>         return Ok(new_val)
>
> assert Range(1, 4).iter().try_fold(0, checked_add).unwrap() == 6
> error = Iter.from_count(50, -10).take(5).try_fold(0, checked_add)
> assert error.unwrap_err() == "overflow"
> assert Seq().iter().try_fold(0, checked_add).unwrap() == 0
> ```

### `try_for_each[E](f: Callable[[T], Result[Any, E]]) -> Result[tuple[()], E]`

Applies a fallible function to each item in the `Iterator`, stopping at the first error and returning that error.

This can also be thought of as the fallible form of [`.for_each()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.for_each> "            for_each[**P](func: Callable[Concatenate[T, P], Any], *args: P.args, **kwargs: P.kwargs) -> None").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `f` | `Callable[[T], Result[Any, E]]` | A function that takes an item of type `T` and returns a [`Result`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[tuple[()], E]` | Returns `Ok(())` if all applications of **f** were successful (i.e., returned [`Ok`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Ok> "            Ok")), or the first error `E` encountered. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Result, Ok, Err
>
> def validate_positive(n: int) -> Result[tuple[()], str]:
>     if n > 0:
>         return Ok("success")
>     return Err(f"Value {n} is not positive")
>
> assert Iter(1, 2, 3, 4, 5).try_for_each(validate_positive).is_ok()
>
> # Short-circuit on first error:
> error = Iter(1, 2, -1, 4).try_for_each(validate_positive).unwrap_err()
> assert error == "Value -1 is not positive"
> ```

### `try_reduce[S, E](func: Callable[[S, S], Result[S, E]]) -> Result[Option[S], E]`

Reduces elements to a single one, short-circuiting on error.

Uses the first element as the initial accumulator. If **func** returns an error, stops immediately.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[[S, S], Result[S, E]]` | Function that reduces two items, returns a [`Result[S, E]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Result> "            Result[T, E] = Ok[T, E] \| Err[T, E]"). | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Result[Option[S], E]` | Final accumulated value or the first error. Returns `Ok(NONE)` for empty iterable. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Ok, Err, Result, Range, Seq
>
> def checked_add(x: int, y: int) -> Result[int, str]:
>     if x + y > 100:
>         return Err("overflow")
>     else:
>         return Ok(x + y)
>
> assert Range(1, 4).iter().try_reduce(checked_add).is_ok()
> assert Seq(50, 60).iter().try_reduce(checked_add).is_err()
> assert Range(0).iter().try_reduce(checked_add).unwrap().is_none()
> ```

### `unique() -> PyoIterator[T]`

Return only unique elements of the `Iterator`.

This has the same effect as collecting the `Iterator` into a [`StableSet`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/index.md#pyochain.collections.StableSet> "            StableSet") (keeps original ordering), but this returns a new `Iterator`.

This means that this operation stay lazy, and can be more efficient depending on the situation.

If you just need unique elements in a collection right away, collecting the `Iterator` into a `set`-like collection may have more raw speed.

Thus

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the unique items. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Set, Seq
>
> data = Seq(1, 1, 2, 2, 3, 3)
>
> assert data.iter().unique().collect(Seq) == Seq(1, 2, 3)
> assert data.pipe(Set).iter().sort() == Vec(1, 2, 3)
> ```

### `unique_by(key: Callable[[T], Any]) -> PyoIterator[T]`

Return only unique elements of the iterable.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `key` | `Callable[[T], Any]` | Function to transform items before comparison. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` of the unique items. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq("cat", "mouse", "dog", "hen")
> assert data.iter().unique_by(key=len).collect(Seq) == Seq("cat", "mouse")
> ```

### `unpack_into[**P, R](func: Callable[Concatenate[T, P], R], *args: P.args, **kwargs: P.kwargs) -> R`

Unpack the `Iterator` in the provided *func*, and return the result.

This is similar to `Pipe::pipe`, but instead of passing `PyoIterator[T]`, we pass the elements inside `PyoIterator[T]`.

This avoids you to do `iterator.pipe(lambda x: (*x))`, improving performance and readability.

> [!NOTE]
>
> This method will consume the `Iterator`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `func` | `Callable[Concatenate[T, P], R]` | Function to call with the unpacked elements of the `Iterator`. | *required* |
| `*args` | `P.args` | Additional positional arguments to pass to *func* | `()` |
| `**kwargs` | `P.kwargs` | Additional keyword arguments to pass to *func* | `{}` |

Returns:

| Type | Description |
| --- | --- |
| `R` | The result of calling *func* with the unpacked elements of the `Iterator` and any additional arguments. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq(1, 2, 3)
>
> def foo(*a: int, x: str) -> str:
>     return x + str(sum(a))
>
> assert data.iter().unpack_into(foo, x="Result: ") == "Result: 6"
> # The example below will work, but is not type safe, as the unpacked elements are passed as explicit positional arguments.
> assert data.iter().unpack_into(lambda a, b, c: a + b + c) == 6
> ```

### `unzip[U, V]() -> tuple[PyoIterator[U], PyoIterator[V]]`

Converts an `Iterator` of pairs into a pair of `Iterator`s.

This function is, in some sense, the opposite of [`zip`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.zip> "            zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]").

Both `Iterator`s share the same underlying source.

Values consumed by one `Iterator` remain in the shared buffer until the other `Iterator` consumes them too.

Returns:

| Type | Description |
| --- | --- |
| `tuple[PyoIterator[U], PyoIterator[V]]` | A tuple containing two `Iterator`s, one for each element of the pairs. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq("a", "b", "c")
> left, right = data.iter().enumerate().unzip()
>
> assert left.collect(Seq) == Seq(0, 1, 2)
> assert right.collect(Seq) == Seq("a", "b", "c")
> ```

### `with_position() -> PyoIterator[tuple[Position, T]]`

Return an `Iterator` over (`Position`, `T`) tuples.

The `Position` indicates whether the item `T` is the first, middle, last, or only element in the `Iterator`.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[Position, T]]` | An `Iterator` of (`Position`, item) tuples. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> data = Seq("a", "b", "c", "d", "e")
> a = data.iter().with_position().collect(Seq)
> assert a == Seq(
>     ("first", "a"),
>     ("middle", "b"),
>     ("middle", "c"),
>     ("middle", "d"),
>     ("last", "e"),
> )
>
> b = data.iter().take(1).with_position().collect(Seq)
> assert b == Seq([("only", "a")])
>
> c = data.iter().take(2).with_position().collect(Seq)
> assert c == Seq(("first", "a"), ("last", "b"))
> ```

### `zip(*others: Iterable[Any], strict: bool = False) -> PyoIterator[tuple[Any, ...]]`

```
zip(*, strict: bool = False) -> PyoIterator[tuple[T]]
```

```
zip[T2](
    iter2: Iterable[T2], /, *, strict: bool = False
) -> PyoIterator[tuple[T, T2]]
```

```
zip[T2, T3](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    /,
    *,
    strict: bool = False,
) -> PyoIterator[tuple[T, T2, T3]]
```

```
zip[T2, T3, T4](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    /,
    *,
    strict: bool = False,
) -> PyoIterator[tuple[T, T2, T3, T4]]
```

```
zip[T2, T3, T4, T5](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
    /,
    *,
    strict: bool = False,
) -> PyoIterator[tuple[T, T2, T3, T4, T5]]
```

```
zip[S](
    *others: Iterable[S], strict: bool = False
) -> PyoIterator[tuple[S, ...]]
```

Yields n-length tuples, where n is the number of iterables passed as positional arguments.

The i-th element in every tuple comes from the i-th iterable argument to `.zip()`.

This continues until the shortest argument is exhausted.

> [!NOTE]
>
> [`map_star`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.map_star> "            map_star[*U, R](func: Callable[[*U], R]) -> PyoIterator[R]") can then be used for subsequent operations on the index and value, in a destructuring manner. This keep the code clean and readable, without index access like `[0]` and `[1]` for inline lambdas.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*others` | `Iterable[Any]` | Other iterables to zip with. | `()` |
| `strict` | `bool` | If `True` and one of the arguments is exhausted before the others, raise a ValueError. | `False` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[tuple[Any, ...]]` | An `Iterator` of tuples containing elements from the zipped `PyoIterator` and other iterables. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> a = Seq(1, 2).iter().zip((10, 20)).collect(Seq)
> assert a == Seq((1, 10), (2, 20))
>
> b = Seq("a", "b").iter().zip((1, 2, 3)).collect(Seq)
> assert b == Seq(("a", 1), ("b", 2))
> ```

### `zip_longest(*others: Iterable[Any]) -> PyoIterator[ZippedLongest[T]]`

```
zip_longest[T2](
    iter2: Iterable[T2],
) -> PyoIterator[tuple[Option[T], Option[T2]]]
```

```
zip_longest[T2, T3](
    iter2: Iterable[T2], iter3: Iterable[T3]
) -> PyoIterator[tuple[Option[T], Option[T2], Option[T3]]]
```

```
zip_longest[T2, T3, T4](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
) -> PyoIterator[
    tuple[Option[T], Option[T2], Option[T3], Option[T4]]
]
```

```
zip_longest[T2, T3, T4, T5](
    iter2: Iterable[T2],
    iter3: Iterable[T3],
    iter4: Iterable[T4],
    iter5: Iterable[T5],
) -> PyoIterator[
    tuple[
        Option[T],
        Option[T2],
        Option[T3],
        Option[T4],
        Option[T5],
    ]
]
```

Make an `Iterator` that aggregates elements from each of `Self` and input `Iterable`s.

If the iterables are of uneven length, missing values are filled-in with [`Null`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Null> "            Null").

Otherwise, wrap elements in [`Some`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Some> "            Some") when they are present.

Iteration continues until the longest iterable is exhausted.

If one of the iterables is potentially infinite, then the resulting `Iterator` should be followed with a method that limits the number of calls.

For example, [`slice`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.slice> "            slice(start: int | None = None, stop: int | None = None, step: int | None = None) -> PyoIterator[T]") or [`take_while`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_iterator/index.md#pyochain.abc._iterator.PyoIterator.take_while> "            take_while(predicate: Callable[[T], object]) -> PyoIterator[T]").

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `*others` | `Iterable[Any]` | Other iterables to zip with. | `()` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[ZippedLongest[T]]` | An `Iterator` of tuples containing optional elements from the zipped iterables. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Iter, Some, NONE, Vec, Seq
>
> out = Seq(1, 2).iter().zip_longest([10]).collect(Vec)
> assert out == [(Some(1), Some(10)), (Some(2), NONE)]
>
> # Can be combined with try collect to filter out the NONE:
> zipped = out.iter().map(lambda x: Iter(x).try_collect()).collect(Vec)
> assert zipped == [Some(Vec(1, 10)), NONE]
> ```

## `PyoMapping`

Bases: `PyoCollection[_K]`, `Mapping[_K, _V_co]`, `Generic[_K, _V_co]`

```

              flowchart TD
              pyochain.abc.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._collection.PyoCollection --> pyochain.abc.PyoMapping
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




              click pyochain.abc.PyoMapping href "" "pyochain.abc.PyoMapping"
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
              pyochain.abc.PyoMutableMapping[PyoMutableMapping]
              pyochain.abc._mappings.PyoMapping[PyoMapping]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._mappings.PyoMapping --> pyochain.abc.PyoMutableMapping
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
                





              click pyochain.abc.PyoMutableMapping href "" "pyochain.abc.PyoMutableMapping"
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

## `PyoMutableSet`

Bases: `PyoSet[T]`, `MutableSet[T]`

```

              flowchart TD
              pyochain.abc.PyoMutableSet[PyoMutableSet]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._set.PyoSet --> pyochain.abc.PyoMutableSet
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
                





              click pyochain.abc.PyoMutableSet href "" "pyochain.abc.PyoMutableSet"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoSet[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoSet> "            PyoSet") and `collections.abc.MutableSet[T]`.

Methods:

| Name | Description |
| --- | --- |
| `clear` | Remove all elements from this set. |

### `clear() -> None`

Remove all elements from this set.

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import SetMut
>
> s = SetMut(1, 2, 3)
> s.clear()
> assert s.len() == 0
> ```

## `DoubleEndedIterator`

Bases: `PyoIterator[T]`, `Protocol`

```

              flowchart TD
              pyochain.abc.DoubleEndedIterator[DoubleEndedIterator]
              pyochain.abc._iterator.PyoIterator[PyoIterator]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterator.PyoIterator --> pyochain.abc.DoubleEndedIterator
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._iterator.PyoIterator
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                





              click pyochain.abc.DoubleEndedIterator href "" "pyochain.abc.DoubleEndedIterator"
              click pyochain.abc._iterator.PyoIterator href "" "pyochain.abc._iterator.PyoIterator"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

An `Iterator` that can be reversed.

This is similar to [`PyoReversible`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoReversible> "            PyoReversible"), but for iterators instead of sequences.

> [!NOTE]
>
> This currently is only provided for type checking purposes when using bounded sorted collections iterators.
>
> Proper support for this protocol will be added in the future (ABC handling, etc...)

**See Also**

- [irange](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_core/index.md#pyochain.collections._sorted._core.SortedCollection.irange> "            irange(minimum: T | None = None, maximum: T | None = None, inclusive: tuple[bool, bool] = (True, True)) -> DoubleEndedIterator[T]")
- [islice](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/collections/_sorted/_core/index.md#pyochain.collections._sorted._core.SortedCollection.islice> "            islice(start: int | None = None, stop: int | None = None) -> DoubleEndedIterator[T]").

## `PyoMutableSequence`

Bases: `PyoSequence[T]`, `MutableSequence[T]`

```

              flowchart TD
              pyochain.abc.PyoMutableSequence[PyoMutableSequence]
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

                              pyochain.abc._sequences.PyoSequence --> pyochain.abc.PyoMutableSequence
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
                





              click pyochain.abc.PyoMutableSequence href "" "pyochain.abc.PyoMutableSequence"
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

Extends [`PyoSequence[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_sequences/index.md#pyochain.abc._sequences.PyoSequence> "            PyoSequence") and `collections.abc.MutableSequence[T]`.

This ABC is the base class for mutable sequence types in pyochain, such as [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec").

This class notably provides various methods inspired from Rust's `Vec` type, which provides memory-efficient in-place operations.

Any concrete subclass must implement the required `MutableSequence` dunder methods:

- `__getitem__`
- `__setitem__`
- `__delitem__`
- `__len__`
- `insert`

Methods:

| Name | Description |
| --- | --- |
| `extend` | Extend a `MutableSequence` with the contents of an `Iterable`. |
| `retain` | Retains only the elements specified by the *predicate*. |
| `truncate` | Shortens the `MutableSequence`, keeping the first *length* elements and dropping the rest. |
| `extract_if` | Creates an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter") which uses a *predicate* to determine if an element in `Self` should be removed. |
| `drain` | Removes the subslice indicated by the given *start* and *end* from the [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), returning an `Iterator` over the removed subslice. |

### `extend(values: Iterable[T]) -> None`

Extend a `MutableSequence` with the contents of an `Iterable`.

`Iterable::__iter__` returns an `Iterator` that produces a series of values, and a `MutableSequence` can also be thought of as a series of values.

This method bridges this gap, allowing you to *extend* a `MutableSequence` by including the contents of that `Iterable`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `values` | `Iterable[T]` | An `Iterable` of values to extend the `MutableSequence` with. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Range
>
> a = Vec(1, 2)
> b = Vec(3, 4)
> a.extend(b)
> assert a == Vec(1, 2, 3, 4)
>
> # extend and collect can be considered two sides of the same coin:
> collected = Range(5).iter().collect(Vec)
> extended = Vec()
> extended.extend(collected)
> assert collected == extended
> ```

### `retain(predicate: Callable[[T], bool]) -> None`

Retains only the elements specified by the *predicate*.

In other words, remove all elements for which the *predicate* function returns `False`.

This is similar to filtering, but operates in place, visiting each element exactly once in forward order.

Compared to `.iter().filter(predicate).collect(Seq)`, this avoids creating a new collection.

The order of the retained elements is preserved.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool]` | A function that returns `True` for elements to keep and `False` for elements to remove. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec, Seq
>
> vec = Vec(1, 2, 3, 4)
> assert vec.retain(lambda x: x % 2 == 0) is None
> assert vec == Vec(2, 4)
> ```
>
> External state may be used to decide which elements to keep.
>
> ```
> vec = Vec(1, 2, 3, 4, 5)
> keep = Seq(False, True, True, False, True).iter()
> vec.retain(lambda _: next(keep))
> assert vec == Vec(2, 3, 5)
> ```

### `truncate(length: int) -> None`

Shortens the `MutableSequence`, keeping the first *length* elements and dropping the rest.

If *length* is greater or equal to the `MutableSequence` current `__len__()`, this has no effect.

`Vec::drain` can emulate `Vec::truncate`, but causes the excess elements to be returned instead of dropped.

This is equivalent to `del seq[length:]`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `length` | `int` | The length to truncate the `MutableSequence` to. | *required* |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> # Truncating a five element vector to two elements:
> vec = Vec(1, 2, 3, 4, 5)
> vec.truncate(2)
> assert vec == Vec(1, 2)
> ```
>
> No truncation occurs when len is greater than the `MutableSequence` current length:
>
> ```
> vec = Vec(1, 2, 3)
> vec.truncate(8)
> assert vec == Vec(1, 2, 3)
> ```
>
> Truncating when len == 0 is equivalent to calling the clear method.
>
> ```
> vec = Vec(1, 2, 3)
> vec.truncate(0)
> assert vec.is_empty()
> ```

### `extract_if(predicate: Callable[[T], bool], start: int = 0, end: int | None = None) -> PyoIterator[T]`

Creates an [`Iter`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Iter> "            Iter") which uses a *predicate* to determine if an element in `Self` should be removed.

If the *predicate* returns `True`, the element is removed from `Self` and yielded.

If the *predicate* returns `False`, the element remains in `Self` and will not be yielded.

You can specify a range for the extraction.

If the returned `Iterator` is not exhausted, e.g. because it is dropped without iterating or the iteration short-circuits, then the remaining elements will be retained.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `predicate` | `Callable[[T], bool]` | A function that takes an element and returns `True` if it should be extracted, or `False` if it should be retained. | *required* |
| `start` | `int` | The starting index of the range to consider for extraction. Defaults to `0`. | `0` |
| `end` | `int \| None` | The ending index of the range to consider for extraction. Defaults to `None`, which means the end of `Self`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` that yields the extracted elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> data = (1, 2, 3, 4, 5)
> vec = Vec(data)
> extracted = vec.extract_if(lambda x: x % 2 == 0).collect(Vec)
> assert extracted == Vec(2, 4)
> assert vec == Vec(1, 3, 5)
> # Extracting with a range
> vec = Vec(data)
> extracted = vec.extract_if(lambda x: x % 2 == 0, 1, 4).collect(Vec)
> assert extracted == Vec(2, 4)
> assert vec == Vec(1, 3, 5)
> ```

### `drain(start: int | None = None, end: int | None = None) -> PyoIterator[T]`

Removes the subslice indicated by the given *start* and *end* from the [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec"), returning an `Iterator` over the removed subslice.

If the `Iterator` is dropped before being fully consumed, it drops the remaining removed elements.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `start` | `int \| None` | Starting index of the subslice to drain. Defaults to `0` if `None`. | `None` |
| `end` | `int \| None` | Ending index of the subslice to drain. Defaults to `len(self)` if `None`. | `None` |

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` over the drained elements. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Vec
>
> v = Vec(1, 2, 3)
> u = v.drain(1).collect(Vec)
> assert v == Vec(
>     1,
> )
> assert u == Vec(2, 3)
> ```
>
> Fully consuming the `Iterator` removes all drained elements
>
> ```
> v = Vec(1, 2, 3)
> v.drain().collect(Vec)
> assert v.is_empty()
> ```
>
> Deleting the `Iterator` will also remove all drained elements.
>
> ```
> vec = Vec(1, 2, 3)
> iterator = vec.drain()
> del iterator
> assert vec.is_empty()
> ```

## `PyoReversible`

Bases: `PyoIterable[T]`, `Protocol`

```

              flowchart TD
              pyochain.abc.PyoReversible[PyoReversible]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._iterable.PyoIterable --> pyochain.abc.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                




              click pyochain.abc.PyoReversible href "" "pyochain.abc.PyoReversible"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoIterable[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoIterable> "            PyoIterable") and `collections.abc.Reversible[T]`.

Methods:

| Name | Description |
| --- | --- |
| `rev` | Return an `Iterator` with the elements of the `Sequence` in reverse order. |

### `rev() -> PyoIterator[T]`

Return an `Iterator` with the elements of the `Sequence` in reverse order.

Returns:

| Type | Description |
| --- | --- |
| `PyoIterator[T]` | An `Iterator` with the elements in reverse order. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Range
>
> assert Seq(1, 2, 3).rev().collect(Seq) == Seq(3, 2, 1)
> assert Range(5).rev().collect(Seq) == Seq(4, 3, 2, 1, 0)
> ```

## `PyoSequence`

Bases: `PyoReversible[T]`, `PyoCollection[T]`, `Sequence[T]`

```

              flowchart TD
              pyochain.abc.PyoSequence[PyoSequence]
              pyochain.abc._sequences.PyoReversible[PyoReversible]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._sequences.PyoReversible --> pyochain.abc.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._sequences.PyoReversible
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                



                pyochain.abc._collection.PyoCollection --> pyochain.abc.PyoSequence
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




              click pyochain.abc.PyoSequence href "" "pyochain.abc.PyoSequence"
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

Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Sequence[T]`.

Is the shared ABC for concrete sequences: [`Seq`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Seq> "            Seq"), [`Range`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Range> "            Range") and [`Vec`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Vec> "            Vec").

Any concrete subclass must implement the required `Sequence` dunder methods:

- `__getitem__`
- `__len__`
- `__contains__`
- `__iter__`

> [!NOTE]
>
> **Example**
>
> ```
> from collections.abc import Iterator
> from pyochain.abc import PyoSequence
> from pyochain import Seq, Some
>
> class MySeq(PyoSequence[int]):
>     def __init__(self, data: list[int]):
>         self._data = data
>     def __getitem__(self, index: int) -> int:
>         return self._data[index]
>
>     def __len__(self) -> int:
>         return len(self._data)
>
>     def __contains__(self, item: int) -> bool:
>         return item in self._data
>
>     def __iter__(self) -> Iterator[int]:
>         return iter(self._data)
>
> my_seq = MySeq([10, 20, 30])
> assert my_seq.first() == 10
> assert my_seq.get(2) == Some(30)
> ```

Methods:

| Name | Description |
| --- | --- |
| `first` | Return the first element of the `Sequence`. |
| `last` | Return the last element of the `Sequence`. |
| `get` | Return the element at the specified index as `Some(value)`, or `None` if the index is out of bounds. |

### `first() -> T`

Return the first element of the `Sequence`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The first element of the `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
> from pyochain.collections import StableSet
>
> data = Seq(1, 2)
> assert data.first() == 1
> # With an Iterator, the equivalent would be:
> assert data.iter().next().unwrap() == 1
> ```

### `last() -> T`

Return the last element of the `Sequence`.

This is similar to `my_sequence[-1]`.

Returns:

| Type | Description |
| --- | --- |
| `T` | The last element of the `Sequence`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq
>
> assert Seq(1, 2, 3).last() == 3
> ```

### `get(index: int | slice[int | None]) -> Option[T] | Option[Sequence[T]]`

```
get(index: int) -> Option[T]
```

```
get(index: slice[int | None]) -> Option[Sequence[T]]
```

Return the element at the specified index as `Some(value)`, or `None` if the index is out of bounds.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `index` | `int \| slice[int \| None]` | The index or slice of the element to retrieve. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `Option[T] \| Option[Sequence[T]]` | `Some(value)` if the index is valid, otherwise `None`. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Seq, Some
>
> data = Seq(10, 20, 30)
> assert data.get(1) == Some(20)
> assert data.get(5).is_none()
> ```

## `PyoSet`

Bases: `PyoCollection[T]`, `Set[T]`, `ABC`

```

              flowchart TD
              pyochain.abc.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._collection.PyoCollection --> pyochain.abc.PyoSet
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




              click pyochain.abc.PyoSet href "" "pyochain.abc.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

Extends [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection") and `collections.abc.Set[T]`.

Is the shared ABC for concrete set-like collections: [`Set`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.Set> "            Set") and [`SetMut`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/core/index.md#pyochain.core.SetMut> "            SetMut").

Any concrete subclass must implement the required `Set` dunder methods:

- `__contains__`
- `__iter__`
- `__len__`

The following informations comes directly from the official Python documentation regarding Set ABCs, and also applies for `PyoSet` and its subclasses:

> Since some set operations create new sets, the default mixin methods need a way to create new instances from an iterable.
>
> The class constructor is assumed to have a signature in the form ClassName(iterable).
>
> That assumption is factored-out to an internal classmethod called \_from\_iterable() which calls cls(iterable) to produce a new set.
>
> If the Set mixin is being used in a class with a different constructor signature,
>
> you will need to override \_from\_iterable() with a classmethod or regular method that can construct new instances from an iterable argument.

**See Also**

The official Python documentation for more details:

https://docs.python.org/3/library/collections.abc.html\#examples-and-recipes

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain.abc import PyoSet
> from collections.abc import Iterator
> from pyochain import Vec
>
> class MySet(PyoSet[int]):
>     def __init__(self, data: set[int]):
>         self._data = data
>
>     def __contains__(self, item: int) -> bool:
>         return item in self._data
>
>     def __iter__(self) -> Iterator[int]:
>         return iter(self._data)
>
>     def __len__(self) -> int:
>         return len(self._data)
>
> my_set = MySet({10, 20, 30})
> assert my_set.is_subset({10, 20, 30, 40})
> assert my_set.is_superset({10})
> x = my_set.iter().sort()
> assert x == Vec(10, 20, 30)
> ```

Methods:

| Name | Description |
| --- | --- |
| `__le__` | Return self\<=value. |
| `__lt__` | Return self\<value. |
| `__gt__` | Return self\>value. |
| `__ge__` | Return self\>=value. |
| `__eq__` | Return self==value. |
| `is_subset` | Test whether all elements of this set are in `other` (including equality). |
| `is_subset_strict` | Test whether all elements of this set are in `other`, excluding equality. |
| `eq` | Test whether this set contains exactly the same elements as `other`. |
| `is_superset` | Test whether all elements of `other` are in this set (including equality). |
| `is_superset_strict` | Test whether all elements of `other` are in this set, excluding equality. |
| `is_disjoint` | Test whether this set and `other` have no elements in common. |
| `intersection` | Create a new set containing only elements present in both sets. |
| `union` | Create a new set containing all unique elements from both sets. |
| `difference` | Create a new set with elements in this set but not in `other`. |
| `symmetric_difference` | Create a new set with elements in either set but not in both. |

### `__le__(other: AbstractSet[Any]) -> bool`

Return self\<=value.

### `__lt__(other: AbstractSet[Any]) -> bool`

Return self\<value.

### `__gt__(other: AbstractSet[Any]) -> bool`

Return self\>value.

### `__ge__(other: AbstractSet[Any]) -> bool`

Return self\>=value.

### `__eq__(other: object) -> bool`

Return self==value.

### `is_subset(other: AbstractSet[Any]) -> bool`

Test whether all elements of this set are in `other` (including equality).

Returns `True` if every element in this set is also present in `other`.

This includes the case where both sets are identical.

Use [`is_subset_strict()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset_strict> "            is_subset_strict(other: AbstractSet[Any]) -> bool") to exclude the equality case.

This is equivalent to the `self <= other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check containment against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements are contained, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_subset({1, 2, 3})  # All elements present
>
> assert Set(1, 2).is_subset({1, 2})  # Also True: they're equal
> assert not Set(1, 4).is_subset({1, 2, 3})  # 4 is not in the other set
> ```

### `is_subset_strict(other: AbstractSet[Any]) -> bool`

Test whether all elements of this set are in `other`, excluding equality.

Returns `True` if every element in this set is also present in `other`, AND `other` contains at least one element not in this set.

This is a proper (or strict) subset relation.

Use [`is_subset()`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset> "            is_subset(other: AbstractSet[Any]) -> bool") if you want to accept equal sets as well.

This is equivalent to the `self < other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check strict containment against. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if this is a strict subset, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_subset_strict({1, 2, 3})  # Proper subset
> assert not Set(1, 2).is_subset_strict({1, 2})  # Equal, not proper
> assert not Set(1, 4).is_subset_strict({1, 2, 3})  # 4 not contained
> ```

### `eq(other: object) -> bool`

Test whether this set contains exactly the same elements as `other`.

Sets are equal if they have the same number of elements and every element in one is present in the other.

This is equivalent to the `self == other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `object` | The set to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if both sets contain identical elements, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).eq({2, 1})  # Same elements, different order
> assert not Set(1, 2).eq({1, 2, 3})  # Different number of elements
> assert Set(1, 2).eq({1, 2})  # Identical
> ```

### `is_superset(other: AbstractSet[Any]) -> bool`

Test whether all elements of `other` are in this set (including equality).

Returns `True` if this set contains every element from `other`.

This is the inverse of [`PyoSet::is_subset`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_subset> "            is_subset(other: AbstractSet[Any]) -> bool") -\>

```
- if A is a subset of B, then B is a superset of A.
```

Use [`PyoSet::is_superset_strict`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_superset_strict> "            is_superset_strict(other: AbstractSet[Any]) -> bool") to exclude equality.

This is equivalent to the `self >= other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check containment for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if all elements from `other` are present, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2, 3).is_superset({1, 2})  # Contains all
> assert Set(1, 2).is_superset({1, 2})  # Also True: they're equal
> assert not Set(1, 2).is_superset({1, 2, 3})  # Missing element 3
> ```

### `is_superset_strict(other: AbstractSet[Any]) -> bool`

Test whether all elements of `other` are in this set, excluding equality.

Returns `True` if this set contains every element from `other`, AND this set has at least one element not in `other`.

This is a proper (or strict) superset relation.

Use [`PyoSet::is_superset`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.is_superset> "            is_superset(other: AbstractSet[Any]) -> bool") if you want to accept equal sets as well.

This is equivalent to the `self > other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Set[Any]` | The set to check strict containment for. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if this is a strict superset, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2, 3).is_superset_strict({1, 2})  # Proper superset
> assert not Set(1, 2).is_superset_strict({1, 2})  # Equal, not proper
> assert not Set(1, 2).is_superset_strict({1, 2, 3})  # Missing element 3
> ```

### `is_disjoint(other: Iterable[Any]) -> bool`

Test whether this set and `other` have no elements in common.

Returns `True` if the intersection of the two sets is empty.

This is the opposite of having any overlap.

This operation is commutative: `A.is_disjoint(B) == B.is_disjoint(A)`.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The set to compare with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `bool` | `True` if no common elements exist, `False` otherwise. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set
>
> assert Set(1, 2).is_disjoint((3, 4))  # No overlap
> assert not Set(1, 2).is_disjoint((2, 3))  # Share element 2
> assert not Set(1, 2).is_disjoint((1, 2))  # Identical sets
> ```

### `intersection(other: Iterable[Any]) -> PyoSet[T]`

Create a new set containing only elements present in both sets.

If the sets have no common elements, the result is empty.

This operation is commutative: `A.intersection(B) == B.intersection(A)`.

This is equivalent to the `self & other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The iterable to intersect with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T]` | A new set containing shared elements only. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> from_set = Set(1, 2)
> assert from_set.intersection({2, 3}) == Set(2)
> assert from_set.intersection({3, 4}) == Set()
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().intersection({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("b", "c")
> from_items = (
>     dct.items().intersection({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> )
> assert from_items == Vec(("b", 2), ("c", 3))
> ```

### `union[S](other: Iterable[S]) -> PyoSet[T | S]`

Create a new set containing all unique elements from both sets.

This operation is commutative: `A.union(B) == B.union(A)`.

This is equivalent to the `self | other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[S]` | The iterable to combine with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T \| S]` | A new set containing all elements from **self** and **other**. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).union({2, 3}).union({4}).iter().sort()
> assert x == Vec(1, 2, 3, 4)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().union({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("a", "b", "c", "d")
> from_items = dct.items().union({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> assert from_items == Vec(("a", 1), ("b", 2), ("c", 3), ("d", 4))
> ```

### `difference(other: Iterable[Any]) -> PyoSet[T]`

Create a new set with elements in this set but not in `other`.

The result contains every element that is in this set EXCEPT those that are also present in `other`.

This is equivalent to the `self - other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[Any]` | The iterable whose elements should be excluded. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T]` | A new set containing elements unique to this set. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).difference({2, 3})
> assert x == Set(1)
> y = Set(1, 2).difference({3, 4}).iter().sort()
> assert y == Vec(1, 2)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().difference({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec(["a"])
> from_items = (
>     dct.items().difference({("b", 2), ("c", 3), ("d", 4)}).iter().sort()
> )
> assert from_items == Vec([("a", 1)])
> ```

### `symmetric_difference[S](other: Iterable[S]) -> PyoSet[T | S]`

Create a new set with elements in either set but not in both.

The result contains elements that are in this set XOR `other`—i.e., elements present in one set but not in both.

This is the opposite of [`PyoSet::intersection`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_set/index.md#pyochain.abc._set.PyoSet.intersection> "            intersection(other: Iterable[Any]) -> PyoSet[T]").

This operation is commutative: `A.symmetric_difference(B) == B.symmetric_difference(A)`.

This is equivalent to the `self ^ other` operator.

Parameters:

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `other` | `Iterable[S]` | The iterable to compute symmetric difference with. | *required* |

Returns:

| Type | Description |
| --- | --- |
| `PyoSet[T \| S]` | A new set containing elements unique to each set. |

> [!NOTE]
>
> **Example**
>
> ```
> from pyochain import Set, Dict, Vec
>
> x = Set(1, 2).symmetric_difference({2, 3}).iter().sort()
> assert x == Vec(1, 3)
> y = Set(1, 2, 3).symmetric_difference({3, 4, 5}).iter().sort()
> assert y == Vec(1, 2, 4, 5)
> dct = Dict(a=1, b=2, c=3)
> from_keys = dct.keys().symmetric_difference({"b", "c", "d"}).iter().sort()
> assert from_keys == Vec("a", "d")
> from_items = (
>     dct
>     .items()
>     .symmetric_difference({("b", 2), ("c", 3), ("d", 4)})
>     .iter()
>     .sort()
> )
> assert from_items == Vec(("a", 1), ("d", 4))
> ```

## `PyoItemsView`

Bases: `PyoMappingView`, `PyoSet[tuple[_K_co, _V_co]]`, `ItemsView[_K_co, _V_co]`, `Generic[_K_co, _V_co]`

```

              flowchart TD
              pyochain.abc.PyoItemsView[PyoItemsView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._views.PyoMappingView --> pyochain.abc.PyoItemsView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc.PyoItemsView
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
                





              click pyochain.abc.PyoItemsView href "" "pyochain.abc.PyoItemsView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the items (key-value pairs) in a pyochain mapping.

Items are represented as tuples of `(key, value)` pairs, and the view supports set-like operations.

**See Also**

[`PyoMapping::items`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.items> "            items() -> PyoItemsView[_K, _V_co]"): Method that returns this view.

## `PyoKeysView`

Bases: `PyoMappingView`, `PyoSet[_K_co]`, `KeysView[_K_co]`

```

              flowchart TD
              pyochain.abc.PyoKeysView[PyoKeysView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._set.PyoSet[PyoSet]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._views.PyoMappingView --> pyochain.abc.PyoKeysView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._set.PyoSet --> pyochain.abc.PyoKeysView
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
                





              click pyochain.abc.PyoKeysView href "" "pyochain.abc.PyoKeysView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._set.PyoSet href "" "pyochain.abc._set.PyoSet"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the keys in a pyochain mapping.

Keys views support set-like operations since dictionary keys are unique.

**See Also**

[`PyoMapping::keys`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.keys> "            keys() -> PyoKeysView[_K]"): Method that returns this view.

## `PyoMappingView`

Bases: `MappingView`, `PyoSized`

```

              flowchart TD
              pyochain.abc.PyoMappingView[PyoMappingView]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]

                              pyochain.abc._collection.PyoSized --> pyochain.abc.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                



              click pyochain.abc.PyoMappingView href "" "pyochain.abc.PyoMappingView"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
            
```

Extends both `MappingView` from `collections.abc` and [`PyoCollection[T]`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/index.md#pyochain.abc.PyoCollection> "            PyoCollection").

Is the base class shared by the views returned by [`PyoMapping`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping> "            PyoMapping") methods.

## `PyoValuesView`

Bases: `PyoMappingView`, `PyoCollection[V]`, `ValuesView[V]`

```

              flowchart TD
              pyochain.abc.PyoValuesView[PyoValuesView]
              pyochain.abc._views.PyoMappingView[PyoMappingView]
              pyochain.abc._collection.PyoCollection[PyoCollection]
              pyochain.abc._iterable.PyoIterable[PyoIterable]
              pyochain.abc._collection.PyoContainer[PyoContainer]
              pyochain.abc._collection.PyoSized[PyoSized]
              pyochain.mixins.Checkable[Checkable]
              pyochain.mixins.Fluent[Fluent]
              pyochain.mixins.Pipe[Pipe]
              pyochain.mixins.Tap[Tap]

                              pyochain.abc._views.PyoMappingView --> pyochain.abc.PyoValuesView
                                pyochain.abc._collection.PyoSized --> pyochain.abc._views.PyoMappingView
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                


                pyochain.abc._collection.PyoCollection --> pyochain.abc.PyoValuesView
                                pyochain.abc._iterable.PyoIterable --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._iterable.PyoIterable
                
                pyochain.mixins.Fluent --> pyochain.abc._iterable.PyoIterable
                                pyochain.mixins.Pipe --> pyochain.mixins.Fluent
                
                pyochain.mixins.Tap --> pyochain.mixins.Fluent
                


                pyochain.abc._collection.PyoContainer --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoContainer
                

                pyochain.abc._collection.PyoSized --> pyochain.abc._collection.PyoCollection
                                pyochain.mixins.Checkable --> pyochain.abc._collection.PyoSized
                




              click pyochain.abc.PyoValuesView href "" "pyochain.abc.PyoValuesView"
              click pyochain.abc._views.PyoMappingView href "" "pyochain.abc._views.PyoMappingView"
              click pyochain.abc._collection.PyoCollection href "" "pyochain.abc._collection.PyoCollection"
              click pyochain.abc._iterable.PyoIterable href "" "pyochain.abc._iterable.PyoIterable"
              click pyochain.abc._collection.PyoContainer href "" "pyochain.abc._collection.PyoContainer"
              click pyochain.abc._collection.PyoSized href "" "pyochain.abc._collection.PyoSized"
              click pyochain.mixins.Checkable href "" "pyochain.mixins.Checkable"
              click pyochain.mixins.Fluent href "" "pyochain.mixins.Fluent"
              click pyochain.mixins.Pipe href "" "pyochain.mixins.Pipe"
              click pyochain.mixins.Tap href "" "pyochain.mixins.Tap"
            
```

A view of the values in a pyochain mapping.

**See Also**

[`PyoMapping::values`](<https://outsquarecapital.github.io/pyochain/autoapi/pyochain/abc/_mappings/index.md#pyochain.abc._mappings.PyoMapping.values> "            values() -> PyoValuesView[_V_co]"): Method that returns this view.
